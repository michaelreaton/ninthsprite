//! SMB1 internal milestone detection and automatic timer events.
//!
//! The profile uses the original game's RAM and CPU-bus contract, not pixels.
//! The start marker is the first transition into SMB1's level engine and
//! player-entry routine (`$0770=1`, `$0772=3`, `$000E=7`). The finish marker is
//! the first instruction-level flagpole-contact write, with a frame-boundary
//! transition fallback for consumers that only observe frames. The evidence
//! classifies normal flagpole contact, flagpole glitches, and transitions that
//! leave the level without a valid flagpole contact separately.

use nes_core::{
    BusAccessKind, ControllerButton, CpuStep, FrameInput, LegalityMode, NesMachine, Replay,
    ReplayError,
};
use serde::{ser::Serializer, Serialize};
use std::collections::hash_map::DefaultHasher;
use std::fmt::Write as _;
use std::hash::{Hash, Hasher};

use crate::{
    frame_driver::{run_frame_with_phase_ram_write_observer, FrameDriverConfig, FramePhaseSummary},
    frame_rule::{FrameRuleConfig, FrameRuleDirection, FrameRuleTiming},
    movie::{AppliedInitialState, InitialStateProvenance},
    validate_inputs, HarnessError,
};

/// SMB1 operation mode variable (`OperMode`).
pub const OPER_MODE: u16 = 0x0770;
/// SMB1 operation subtask (`OperMode_Task`).
pub const OPER_MODE_TASK: u16 = 0x0772;
/// SMB1 game-engine routine selector (`GameEngineSubroutine`).
pub const GAME_ENGINE_SUBROUTINE: u16 = 0x000E;
/// SMB1 player state (`Player_State`).
pub const PLAYER_STATE: u16 = 0x001D;
/// SMB1 player page coordinate (`Player_PageLoc`).
pub const PLAYER_PAGE: u16 = 0x006D;
/// SMB1 player screen X coordinate (`Player_X_Position`).
pub const PLAYER_X: u16 = 0x0086;
/// SMB1 player screen Y coordinate (`Player_Y_Position`).
pub const PLAYER_Y: u16 = 0x00CE;
/// SMB1 player page-high Y coordinate (`Player_Y_HighPos`).
pub const PLAYER_Y_HIGH: u16 = 0x00B5;
/// SMB1 player horizontal speed (`Player_X_Speed`).
pub const PLAYER_X_SPEED: u16 = 0x0057;
/// SMB1 absolute horizontal speed retained from the prior movement pass
/// (`Player_XSpeedAbsolute`).
pub const PLAYER_X_SPEED_ABSOLUTE: u16 = 0x0700;
/// SMB1 player-facing direction (`PlayerFacingDir`).
pub const PLAYER_FACING_DIR: u16 = 0x0033;
/// SMB1 player movement direction (`Player_MovingDir`).
pub const PLAYER_MOVING_DIR: u16 = 0x0045;
/// SMB1 fractional horizontal-force accumulator (`Player_X_MoveForce`).
pub const PLAYER_X_MOVE_FORCE: u16 = 0x0705;
/// SMB1 fractional vertical-position accumulator used while climbing
/// (`Player_YMF_Dummy`).
pub const PLAYER_Y_MOVE_FORCE_DUMMY: u16 = 0x0416;
/// Prior-frame A/B button state consumed by jump initiation and jump cutting
/// (`PreviousA_B_Buttons`).
pub const PREVIOUS_A_B_BUTTONS: u16 = 0x000D;
/// Vertical position captured when the current jump began
/// (`JumpOrigin_Y_Position`).
pub const JUMP_ORIGIN_Y_POSITION: u16 = 0x0708;
/// Maximum upward displacement before a released jump switches to falling
/// force (`DiffToHaltJump`).
pub const DIFF_TO_HALT_JUMP: u16 = 0x0706;
/// Current upward vertical force (`VerticalForce`).
pub const VERTICAL_FORCE: u16 = 0x0709;
/// Falling or released-jump vertical force (`VerticalForceDown`).
pub const VERTICAL_FORCE_DOWN: u16 = 0x070A;
/// SMB1 running-state byte (`RunningSpeed`).
pub const RUNNING_SPEED: u16 = 0x0703;
/// SMB1 running grace timer (`RunningTimer`).
pub const RUNNING_TIMER: u16 = 0x0783;
/// SMB1 side-collision timer (`SideCollisionTimer`).
pub const SIDE_COLLISION_TIMER: u16 = 0x0785;
/// SMB1 climbing side-movement timer (`ClimbSideTimer`).
pub const CLIMB_SIDE_TIMER: u16 = 0x0789;
/// SMB1 frame-rule phase byte (`FrameCounter`/frame-rule state).
pub const FRAME_RULE: u16 = 0x077F;
/// SMB1 player vertical speed (`Player_Y_Speed`).
pub const PLAYER_Y_SPEED: u16 = 0x009F;
/// SMB1 fractional vertical-force accumulator (`Player_Y_MoveForce`).
///
/// Vertical speed is not updated by a constant each frame. SMB1 carries a
/// fractional remainder here and only decrements the integer speed when it
/// overflows, which is why a jump's decay looks like "minus five for six
/// frames, then minus four for six" rather than a smooth curve. Any model of
/// the arc that fits a curve to the integer speed alone will drift over the
/// forty-two frames a jump lasts, and drift in exactly the frames that decide
/// whether a landing clears a gap.
pub const PLAYER_Y_MOVE_FORCE: u16 = 0x0433;

/// Player size: zero when big, one when small.
///
/// `PLAYER_Y` is the top of the sprite, so the feet are that plus the height
/// this selects. Reading the top as the feet puts every collision probe two
/// rows high, which looks plausible on a flat floor and is wrong everywhere
/// that matters.
pub const PLAYER_SIZE: u16 = 0x0754;
/// SMB1 player crouching state (`CrouchingFlag`).
pub const CROUCHING_FLAG: u16 = 0x0714;
/// SMB1 water-level movement state (`SwimmingFlag`).
pub const SWIMMING_FLAG: u16 = 0x0704;
/// Height in pixels of the player when big.
pub const PLAYER_HEIGHT_BIG: u32 = 32;
/// Height in pixels of the player when small.
pub const PLAYER_HEIGHT_SMALL: u32 = 16;

/// First of SMB1's two collision block buffers.
///
/// The game builds these itself every frame and uses them for the player's
/// own collision tests, so they are the level's solidity as the ROM sees it,
/// already decoded — no second parse of the area object stream can be more
/// authoritative than the buffer the game is colliding against. Each buffer
/// holds one page as thirteen rows of sixteen columns; a non-zero cell is
/// solid. The page's low bit chooses the buffer.
pub const BLOCK_BUFFER_1: u16 = 0x0500;
/// Second collision block buffer, holding the odd page.
pub const BLOCK_BUFFER_2: u16 = 0x05D0;
/// Bytes in one collision block buffer: thirteen rows of sixteen columns.
pub const BLOCK_BUFFER_LEN: u16 = 0x00D0;
/// Columns per collision block buffer row.
pub const BLOCK_BUFFER_COLUMNS: u16 = 16;
/// Divisor taking a player Y position to a collision buffer row.
///
/// Calibrated, not derived: over 1,676 grounded frames of a real route, the
/// row whose cell is solid beneath the player is `Player_Y / 16` on 98.5% of
/// them, and no offset improves it. The player's height does not enter — a
/// big player's Y and a small player's Y each already index the row their
/// feet rest on. The remaining frames are the player standing on an enemy, on
/// a moving platform the buffer does not hold, or straddling a page boundary.
pub const BLOCK_BUFFER_ROW_DIVISOR: u32 = 16;
/// Pixels per collision block, square.
pub const BLOCK_SIZE: u16 = 16;
/// SMB1 player collision bitfield (`Player_CollisionBits`).
pub const PLAYER_COLLISION_BITS: u16 = 0x0490;
/// SMB1 area type (`AreaType`).
pub const AREA_TYPE: u16 = 0x074E;
/// SMB1 level-data pointer selector (`AreaPointer`).
///
/// This is a *pending* selector, not an identity: an enemy-stream row-`$0E`
/// object overwrites it the moment the level parser reaches the object, which
/// is well before the player enters the pipe it arms. Code that needs to know
/// which area is currently loaded must read [`AREA_TYPE`] and
/// [`AREA_ADDRESS_OFFSET`], which the ROM writes once per area load.
pub const AREA_POINTER: u16 = 0x0750;
/// SMB1 loaded-area selector low bits (`AreaAddrOffset`).
///
/// Written only by the ROM's `GetAreaDataAddrs`, so `(AREA_TYPE << 5) |
/// AREA_ADDRESS_OFFSET` is the stable identity of the area now running.
pub const AREA_ADDRESS_OFFSET: u16 = 0x074F;
/// SMB1 world number (`WorldNumber`).
pub const WORLD_NUMBER: u16 = 0x075F;
/// SMB1 area/level number (`AreaNumber`).
pub const AREA_NUMBER: u16 = 0x0760;
/// SMB1 level number within the current world (`LevelNumber`).
pub const LEVEL_NUMBER: u16 = 0x075C;
/// SMB1 left edge of the camera (`ScreenLeft_X_Pos`).
pub const SCREEN_LEFT_X: u16 = 0x071C;
/// SMB1 page containing the left edge of the camera (`ScreenLeft_PageLoc`).
pub const SCREEN_LEFT_PAGE: u16 = 0x071A;
/// SMB1 player X coordinate relative to the camera (`Player_Rel_XPos`).
pub const PLAYER_RELATIVE_X: u16 = 0x03AD;
/// SMB1 prior-frame player position consumed by `ScrollHandler`
/// (`Player_Pos_ForScroll`).
pub const PLAYER_POSITION_FOR_SCROLL: u16 = 0x0755;
/// SMB1 flag that prevents player-driven horizontal scrolling (`ScrollLock`).
pub const SCROLL_LOCK: u16 = 0x0723;
/// SMB1 remaining area-parser subtask (`AreaParserTaskNum`).
pub const AREA_PARSER_TASK_NUMBER: u16 = 0x071F;
/// SMB1 remaining renderer column-set count (`ColumnSets`).
pub const COLUMN_SETS: u16 = 0x071E;
/// SMB1 page currently being rendered into the collision buffers
/// (`CurrentPageLoc`).
pub const CURRENT_PAGE_LOCATION: u16 = 0x0725;
/// SMB1 metatile column currently being rendered (`CurrentColumnPos`).
pub const CURRENT_COLUMN_POSITION: u16 = 0x0726;
/// SMB1 current collision-buffer column (`BlockBufferColumnPos`).
pub const BLOCK_BUFFER_COLUMN_POSITION: u16 = 0x06A0;
/// SMB1 current level-data cursor (`AreaDataOffset`).
pub const AREA_DATA_OFFSET: u16 = 0x072C;
/// SMB1 three-slot active area-object length buffer (`AreaObjectLength`).
pub const AREA_OBJECT_LENGTH: u16 = 0x0730;
/// Number of active slots in SMB1's area-object length buffer.
pub const AREA_OBJECT_LENGTH_SLOTS: usize = 3;
/// SMB1 horizontal scroll amount for the current frame (`Player_X_Scroll`).
pub const PLAYER_X_SCROLL: u16 = 0x06FF;
/// SMB1 horizontal platform force added by `ScrollHandler`
/// (`Platform_X_Scroll`).
pub const PLATFORM_X_SCROLL: u16 = 0x03A1;
/// SMB1 latched Y coordinate at flagpole collision (`FlagpoleCollisionYPos`).
pub const FLAGPOLE_COLLISION_Y: u16 = 0x070F;
/// SMB1 screen update task (`ScreenRoutineTask`).
pub const SCREEN_ROUTINE_TASK: u16 = 0x073C;
/// SMB1 screen update countdown (`ScreenTimer`).
pub const SCREEN_TIMER: u16 = 0x07A0;
/// SMB1 copy of the PPU sprite-zero-hit state (`Sprite0HitDetectFlag`).
pub const SPRITE0_HIT_DETECT_FLAG: u16 = 0x0722;
/// SMB1 star-flag task selector (`StarFlagTaskControl`).
pub const STAR_FLAG_TASK_CONTROL: u16 = 0x0746;
/// SMB1 long-timer phase (`IntervalTimerControl`).
pub const INTERVAL_TIMER_CONTROL: u16 = 0x077F;
/// SMB1 per-object long timer base (`EnemyIntervalTimer`).
pub const ENEMY_INTERVAL_TIMER: u16 = 0x0796;
/// SMB1 displayed game-timer digit base (`GameTimerDisplay`).
pub const GAME_TIMER_DISPLAY: u16 = 0x07F8;
/// SMB1 star-flag object identifier.
pub const STAR_FLAG_OBJECT_ID: u8 = 0x31;

/// SMB1 remaining-lives counter (`NumberofLives`).
///
/// The ROM decrements this exactly once per death and increments it on a
/// 1-up, which makes it the only unambiguous death signal: the dying
/// animation state can be sampled more than once or missed between frames.
pub const NUMBER_OF_LIVES: u16 = 0x075A;

/// SMB1 victory operation mode (`VictoryMode`).
pub const VICTORY_MODE: u8 = 2;
/// SMB1 game-over operation mode (`GameOverMode`).
pub const GAME_OVER_MODE: u8 = 3;
/// Zero-based final world used by the final-world victory guard.
pub const FINAL_WORLD_NUMBER: u8 = 7;
/// Zero-based final level used by the final-world victory guard.
pub const FINAL_LEVEL_NUMBER: u8 = 3;
/// SMB1 castle area type used by the final-world victory guard.
pub const FINAL_CASTLE_AREA_TYPE: u8 = 3;

/// SMB1 enemy-buffer active flag base address (`Enemy_Flag`).
pub const ENEMY_FLAG: u16 = 0x000F;
/// SMB1 enemy-buffer identifier base address (`Enemy_ID`).
pub const ENEMY_ID: u16 = 0x0016;
/// SMB1 enemy-buffer state base address (`Enemy_State`).
pub const ENEMY_STATE: u16 = 0x001E;
/// SMB1 enemy-buffer horizontal-speed base address (`Enemy_X_Speed`).
pub const ENEMY_X_SPEED: u16 = 0x0058;
/// SMB1 enemy-buffer page-coordinate base address (`Enemy_PageLoc`).
pub const ENEMY_PAGE: u16 = 0x006E;
/// SMB1 enemy-buffer screen-X base address (`Enemy_X_Position`).
pub const ENEMY_X: u16 = 0x0087;
/// SMB1 enemy-buffer vertical-speed base address (`Enemy_Y_Speed`).
pub const ENEMY_Y_SPEED: u16 = 0x00A0;
/// SMB1 enemy-buffer high-Y base address (`Enemy_Y_HighPos`).
pub const ENEMY_Y_HIGH: u16 = 0x00B6;
/// SMB1 enemy-buffer screen-Y base address (`Enemy_Y_Position`).
pub const ENEMY_Y: u16 = 0x00CF;
/// SMB1 enemy-buffer relative-X base address (`Enemy_Rel_XPos`).
pub const ENEMY_REL_X: u16 = 0x03AE;
/// SMB1 enemy-buffer relative-Y base address (`Enemy_Rel_YPos`).
pub const ENEMY_REL_Y: u16 = 0x03B9;
/// SMB1 per-enemy collision latch base address (`Enemy_CollisionBits`).
pub const ENEMY_COLLISION_BITS: u16 = 0x0491;
/// Bit set by the ROM after an accepted player/enemy bounding-box collision.
pub const ENEMY_COLLISION_CONTACT_BIT: u8 = 0x01;
/// Bit set in an enemy state after the ROM handles a stomped fish.
pub const ENEMY_DEFEATED_STATE_BIT: u8 = 0x20;
/// Player vertical speed written by the ROM for an ordinary enemy stomp.
pub const PLAYER_STOMP_BOUNCE_SPEED: u8 = 0xFD;
/// Number of ordinary moving-enemy slots used by `FindEmptyEnemySlot`.
pub const SMB1_MOVING_ENEMY_SLOT_COUNT: usize = 5;
/// Total enemy slots exposed by the ROM, including the reserved slot 5 used
/// by the flag and other special-use objects.
pub const SMB1_ENEMY_SLOT_COUNT: usize = SMB1_MOVING_ENEMY_SLOT_COUNT + 1;
/// SMB1 object identifier for a flying Cheep-Cheep.
pub const FLYING_CHEEP_CHEEP_ID: u8 = 0x14;

/// Maximum number of compact run events retained by one timeline report.
pub const MAX_SMB1_RUN_EVENTS: usize = 4_096;
/// Maximum number of fish interaction transitions retained by one timing
/// report. Counts and slot masks remain complete when this sample cap is hit.
pub const MAX_SMB1_FISH_INTERACTION_EVENTS: usize = 32;

/// Current version of the SMB1 timing and finish-classification contract.
pub const SMB1_TIMING_PROFILE_VERSION: u32 = 18;

/// First flagpole-contact Y value that exits the slide early enough to be a
/// partial/half flagpole glitch.
pub const SMB1_FLAGPOLE_PARTIAL_MIN_Y: u8 = 0xA2;
/// First flagpole-contact Y value associated with the full flagpole glitch.
pub const SMB1_FLAGPOLE_FULL_MIN_Y: u8 = 0xA5;
/// Maximum number of completed frames retained by the post-contact verifier.
/// The window spans the flagpole handoff through the ROM's end-level task so a
/// high contact is not promoted to `full` merely because a short early sample
/// was stationary. A rightward walk, damage/death, or course transition is
/// decisive before this cap.
pub const SMB1_FLAGPOLE_POST_CONTACT_MAX_FRAMES: u16 = 512;

/// Radix used to keep the primary SMB1 search score ahead of any
/// baseline-trajectory tie-break distance.
pub const SMB1_SEARCH_SCORE_RADIX: u64 = 1_000_000_000;

// Route distance is a bounded heuristic nudge inside the primary score. It is
// smaller than the full position/speed range, while these bytes remain parser
// state rather than an ordinal map of forward progress.
const SMB1_WAYPOINT_WORLD_DISTANCE_WEIGHT: u64 = 100_000;
const SMB1_WAYPOINT_AREA_DISTANCE_WEIGHT: u64 = 10_000;
const SMB1_WAYPOINT_POINTER_DISTANCE_WEIGHT: u64 = 1_000;
const SMB1_POST_LATCH_Y_DISTANCE_WEIGHT: u64 = 10_000;
const SMB1_POST_LATCH_LATCH_MISMATCH_PENALTY: u64 = 1_000_000;
const SMB1_POST_LATCH_TASK_DISTANCE_WEIGHT: u64 = 100_000;
const SMB1_FLAGPOLE_GATE_ENGINE_DISTANCE_WEIGHT: u64 = 100_000;
const SMB1_FLAGPOLE_GATE_LATCH_MISSING_PENALTY: u64 = 1_000_000;
const SMB1_FLAGPOLE_GATE_CLOSED_PENALTY: u64 = 500_000;

/// SMB1's interval timer counts down from 20 and fires its long-timer work
/// when it rolls past zero, leaving the observed phase at 20 again.
pub const SMB1_FRAME_RULE_CONFIG: FrameRuleConfig = FrameRuleConfig::new(
    "smb1-interval-timer",
    21,
    20,
    FrameRuleDirection::Descending,
);

/// Endpoint detector selected by a timing/search profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Smb1EndpointProfile {
    /// The level ends at a classified flagpole contact/slide.
    Flagpole,
    /// The final castle ends at the verified final-world victory transition.
    FinalVictory,
}

/// Boundary whose milestone determines a non-final SMB1 timing result.
///
/// Flag contact preserves the historical split and frame-rule behavior.
/// Course transition is opt-in and measures the verified next-course load.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Smb1ResultBoundary {
    /// Stop the timing interval at the classified flagpole contact.
    #[default]
    FlagContact,
    /// Stop the timing interval at the expected next-course load.
    CourseTransition,
}

impl Smb1ResultBoundary {
    /// Stable report label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FlagContact => "flag_contact",
            Self::CourseTransition => "course_transition",
        }
    }
}

impl Smb1EndpointProfile {
    /// Select the endpoint profile for the existing SMB1 level selector.
    #[must_use]
    pub const fn for_level(level: Option<Smb1LevelIdentity>) -> Self {
        match level {
            Some(level)
                if level.world == FINAL_WORLD_NUMBER && level.area == FINAL_LEVEL_NUMBER =>
            {
                Self::FinalVictory
            }
            _ => Self::Flagpole,
        }
    }

    /// Stable report/CLI label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Flagpole => "flagpole",
            Self::FinalVictory => "final_victory",
        }
    }
}

/// Maximum source-movie length difference accepted by the Maru/HappyLee
/// comparison contract before the result is treated as a run-identity or
/// loader problem rather than a timing comparison.
pub const MAX_COMPARISON_INPUT_FRAME_DELTA: i64 = 120;

/// Classification of the route end used by an SMB1 timing measurement.
///
/// The measurement intentionally keeps an explicit unknown class. A route is
/// never silently called a normal flagpole when the internal evidence is not
/// sufficient to distinguish it from a glitch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Smb1FinishVariant {
    /// The canonical climbing collision path latched the flagpole Y value.
    NormalFlagpole,
    /// The game entered the flagpole-slide path without the canonical contact
    /// evidence, or contact happened from an anomalous internal state.
    FlagpoleGlitch,
    /// A flagpole contact write was observed, but the available state did not
    /// prove which route produced it.
    UnclassifiedFlagpoleContact,
    /// The level engine exited through the death/restart path without a
    /// flagpole contact.
    DeathOrRestartWithoutFlagpole,
    /// The level left its game-engine task without any valid flagpole contact.
    NextLevelTransitionWithoutFlagpole,
    /// The level engine exited, but the retained state did not prove whether
    /// it was a completion transition or a death/restart.
    UnclassifiedLevelTransitionWithoutFlagpole,
    /// The final-world/final-level victory transition was observed. This is
    /// comparable only with another `FinalVictory` endpoint, never with a
    /// flagpole interval.
    FinalVictory,
}

/// Finer classification for the broad `FlagpoleGlitch` finish family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Smb1FlagpoleGlitchKind {
    /// The slide exits early, but the game still performs the end-level walk.
    Partial,
    /// The slide exits through the base-block path and skips the end-level
    /// walk in the bounded verification window.
    Full,
    /// The contact or post-contact state did not prove either glitch kind.
    Unclassified,
}

/// Additive diagnostic outcome for the bounded post-contact proof.
///
/// This is deliberately separate from [`Smb1FlagpoleGlitchKind`]. The latter
/// is the strict promotion field and remains limited to proven `partial` and
/// `full` routes; this enum preserves informative near misses without making
/// them comparable or promotable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Smb1FlagpolePostContactOutcome {
    /// No flagpole contact proof applies to this finish.
    NotApplicable,
    /// A contact was observed and its bounded proof is still in flight.
    ProofPending,
    /// A partial flagpole glitch was proven and the end-level walk occurred.
    ConfirmedPartial,
    /// A full flagpole glitch was proven without a rightward end-level walk.
    ConfirmedFull,
    /// A high-Y contact stayed stationary through the bounded observation
    /// cap, but the stream ended before a terminal level transition proved a
    /// full glitch.
    HighContactNoWalkBounded,
    /// A high-Y contact was followed by a rightward end-level walk.
    HighContactWithWalk,
    /// A high-Y contact did not prove a full handoff within the bounded cap.
    HighContactTimeout,
    /// A partial-range contact did not prove the end-level walk within the
    /// bounded proof cap.
    PartialContactTimeout,
    /// A low-Y contact was followed by a rightward end-level walk.
    LowContactWithWalk,
    /// A contact was too low to prove partial/full before the bounded cap.
    LowContactTimeout,
    /// Damage, death, or a course transition invalidated the proof.
    InvalidatedByDamageOrDeath,
    /// The supplied input stream ended before the bounded proof completed.
    InputEndedBeforeProof,
}

impl Smb1FlagpolePostContactOutcome {
    /// Stable report/CLI label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NotApplicable => "not_applicable",
            Self::ProofPending => "proof_pending",
            Self::ConfirmedPartial => "confirmed_partial",
            Self::ConfirmedFull => "confirmed_full",
            Self::HighContactNoWalkBounded => "high_contact_no_walk_bounded",
            Self::HighContactWithWalk => "high_contact_with_walk",
            Self::HighContactTimeout => "high_contact_timeout",
            Self::PartialContactTimeout => "partial_contact_timeout",
            Self::LowContactWithWalk => "low_contact_with_walk",
            Self::LowContactTimeout => "low_contact_timeout",
            Self::InvalidatedByDamageOrDeath => "invalidated_by_damage_or_death",
            Self::InputEndedBeforeProof => "input_ended_before_proof",
        }
    }
}

impl Smb1FlagpoleGlitchKind {
    /// Whether this value is a proven route kind rather than an unknown.
    #[must_use]
    pub const fn is_classified(self) -> bool {
        matches!(self, Self::Partial | Self::Full)
    }

    /// Stable report/CLI label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Partial => "partial",
            Self::Full => "full",
            Self::Unclassified => "unclassified",
        }
    }
}

impl Smb1FinishVariant {
    /// Whether this finish class is allowed by the strict timing comparison.
    #[must_use]
    pub const fn is_comparable(self) -> bool {
        matches!(
            self,
            Self::NormalFlagpole | Self::FlagpoleGlitch | Self::FinalVictory
        )
    }
}

/// Independent timing-evidence flags retained separately from the strict
/// comparison and promotion booleans.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct Smb1ComparisonEvidence {
    /// Whether both measurements contain a level-start-to-configured-endpoint
    /// interval, regardless of whether their finish classes are comparable.
    pub timing_complete: bool,
    /// Whether both measurements contain the same valid finish class.
    pub finish_variant_match: bool,
    /// Whether the finer partial/full glitch kind matches. This is evidence,
    /// not a gate: proven partial and full routes remain comparable as the
    /// same broad flagpole family.
    pub flagpole_glitch_kind_match: bool,
    /// Whether both endpoints have a proven applicable glitch kind (or are
    /// non-glitch comparable endpoints where a glitch kind is not applicable).
    pub flagpole_glitch_kind_classified: bool,
    /// Whether both measurements use the same periodic-rule configuration.
    pub frame_rule_config_match: bool,
    /// Whether both measurements use the same frame handoff phase.
    pub frame_phase_match: bool,
    /// Whether both measurements use the same SMB1 timing/classifier profile.
    /// A mismatch is a hard comparison gate because the finish evidence may
    /// have been interpreted under different rules.
    pub timing_profile_version_match: bool,
}

/// Internal SMB1 world/area identity used to select a level split.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Smb1LevelIdentity {
    /// Internal zero-based world number (`WorldNumber`).
    pub world: u8,
    /// Internal zero-based area number (`AreaNumber`).
    pub area: u8,
}

/// Startup state that the SMB1 measurement actually applied to the own core.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Smb1AppliedInitialState {
    /// Deterministic emulator clean-reset initialization.
    CleanReset,
    /// A power-on/reset path distinct from the harness clean-reset contract.
    PowerOnReset,
    /// A serialized state was actually applied before input execution.
    AppliedState {
        /// Digest of the applied serialized state.
        sha256: String,
    },
    /// A verified own-core checkpoint was applied for segmented validation.
    Checkpoint {
        /// Deterministic checkpoint identity.
        fingerprint: u64,
    },
}

/// Machine-readable distinction between applied startup state and embedded
/// source-container metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Smb1InitialStateProvenance {
    /// Startup state actually applied to the emulator.
    pub applied_initial_state: Smb1AppliedInitialState,
    /// Embedded foreign-container state hash, retained as audit metadata.
    pub embedded_initial_state_sha256: Option<String>,
}

impl Smb1InitialStateProvenance {
    /// Build provenance for the current clean-reset replay path.
    #[must_use]
    pub fn clean_reset(embedded_sha256: Option<[u8; 32]>) -> Self {
        Self {
            applied_initial_state: Smb1AppliedInitialState::CleanReset,
            embedded_initial_state_sha256: embedded_sha256.map(|hash| hex_bytes(&hash)),
        }
    }

    /// Build provenance for a verified checkpoint continuation.
    #[must_use]
    pub const fn checkpoint(fingerprint: u64) -> Self {
        Self {
            applied_initial_state: Smb1AppliedInitialState::Checkpoint { fingerprint },
            embedded_initial_state_sha256: None,
        }
    }

    /// Convert the legacy replay-header field into its current meaning.
    #[must_use]
    pub fn from_replay(replay: &Replay) -> Self {
        Self::clean_reset(nonzero_hash(&replay.header.initial_state_sha256))
    }
}

impl From<&InitialStateProvenance> for Smb1InitialStateProvenance {
    fn from(provenance: &InitialStateProvenance) -> Self {
        let applied_initial_state = match &provenance.applied {
            AppliedInitialState::CleanReset => Smb1AppliedInitialState::CleanReset,
            AppliedInitialState::AppliedStateSha256(hash) => {
                Smb1AppliedInitialState::AppliedState {
                    sha256: hex_bytes(hash),
                }
            }
        };
        Self {
            applied_initial_state,
            embedded_initial_state_sha256: provenance
                .embedded_sha256
                .as_ref()
                .map(|hash| hex_bytes(hash)),
        }
    }
}

/// Full internal course identity used by a multi-level SMB1 run timeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Smb1CourseIdentity {
    /// Internal zero-based world number (`WorldNumber`).
    pub world: u8,
    /// Internal level number within the world (`LevelNumber`).
    pub level: u8,
    /// Internal area number (`AreaNumber`), retained because warps can share
    /// a world/level with different loaded area data.
    pub area: u8,
    /// Loaded area type (`AreaType`).
    pub area_type: u8,
}

impl Smb1CourseIdentity {
    fn is_initialized(self) -> bool {
        self.world != u8::MAX
            && self.level != u8::MAX
            && self.area != u8::MAX
            && self.area_type != u8::MAX
    }
}

/// Event kinds emitted by the emulator-only full-run timeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Smb1RunEventKind {
    /// A new player-entry routine for a loaded course.
    LevelStart,
    /// A flagpole contact or slide was observed.
    FlagTouch,
    /// The player entered the death/restart path without flag contact.
    DeathOrRestart,
    /// The level changed or left the engine without flag contact.
    LevelTransitionWithoutFlagpole,
    /// An ordinary victory-mode entry that is not the verified final clear.
    VictoryMode,
    /// The verified final-world/final-level victory-mode entry.
    FinalVictory,
    /// SMB1 entered game-over mode.
    GameOver,
    /// The supplied source ended before a terminal clear or game over.
    SourceExhaustion,
}

/// Terminal outcome of a full-run timeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Smb1RunTermination {
    /// Final-world/final-level victory mode was observed.
    FinalVictory,
    /// Game-over mode was observed before a final clear.
    GameOver,
    /// All supplied source inputs were consumed without a terminal clear.
    SourceExhaustion,
    /// The bounded event history could not retain another event.
    EventHistoryLimit,
}

/// One compact internal event in a full-run timeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Smb1RunEvent {
    /// Stable event schema identifier.
    pub schema: &'static str,
    /// Event kind.
    pub kind: Smb1RunEventKind,
    /// One-based attempt number across the supplied run.
    pub attempt: u32,
    /// Course identity observed at the event boundary.
    pub course: Smb1CourseIdentity,
    /// Exact CPU/PPU milestone for the event.
    pub milestone: Smb1Milestone,
    /// Internal state at the event boundary; no rendered pixels are retained.
    pub state: Smb1FrameState,
    /// Finish class when the event was derived from level-exit evidence.
    pub finish_variant: Option<Smb1FinishVariant>,
    /// Compact bus/state evidence for a flag or non-flag transition.
    pub finish_evidence: Option<Smb1FinishEvidence>,
    /// Whether this event ended the timeline.
    pub terminal: bool,
}

/// Emulator-only multi-level SMB1 run timeline.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Smb1RunTimeline {
    /// Stable report schema identifier.
    pub schema: &'static str,
    /// Report schema revision.
    pub schema_version: u32,
    /// SMB1 timing-profile revision used to interpret the state fields.
    pub profile_version: u32,
    /// Target ROM SHA-256.
    pub rom_sha256: String,
    /// Source movie/replay SHA-256.
    pub source_sha256: String,
    /// Applied-versus-embedded startup provenance. The applied value is the
    /// state used by the own core; the embedded value is source metadata only.
    pub initial_state_provenance: Smb1InitialStateProvenance,
    /// Hash of a source-embedded initial savestate, when the source format
    /// carries one. The own-core clean-reset measurement does not apply that
    /// legacy state; this field is retained as a compatibility alias for the
    /// embedded hash in `initial_state_provenance`.
    pub source_initial_state_sha256: Option<String>,
    /// Measurement provenance.
    pub validation_scope: &'static str,
    /// Frame handoff phase used during measurement.
    pub frame_phase: FramePhaseSummary,
    /// Number of source inputs declared by the replay.
    pub input_frames: usize,
    /// Number of input frames consumed before terminal detection or source end.
    pub executed_frames: usize,
    /// Explicit terminal outcome; source exhaustion is never success.
    pub final_outcome: Smb1RunTermination,
    /// Absolute frame of the verified final clear, when present.
    pub final_clear_frame: Option<u64>,
    /// True only when final-world/final-level victory mode was observed.
    pub full_run_clear: bool,
    /// Course identity used to prove the final endpoint.
    pub final_endpoint: Option<Smb1CourseIdentity>,
    /// Ordered bounded event history for AI and audit consumers.
    pub events: Vec<Smb1RunEvent>,
    /// Internal state at the final observed boundary.
    pub final_state: Smb1FrameState,
    /// Human-readable terminal detector contract.
    pub termination_trigger: &'static str,
}

/// A JSON boolean used as a typed full-run promotion gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Smb1RunGate(bool);

impl Smb1RunGate {
    /// Returns whether this gate passes.
    pub const fn is_pass(self) -> bool {
        self.0
    }
}

impl From<bool> for Smb1RunGate {
    fn from(value: bool) -> Self {
        Self(value)
    }
}

impl Serialize for Smb1RunGate {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_bool(self.0)
    }
}

/// Boolean promotion gates for a full-run SMB1 comparison.
///
/// The fields are flattened in serialized reports so the JSON contract stays
/// compact and backwards-readable while the Rust model keeps related gates
/// together instead of presenting an unstructured collection of flags.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Smb1RunComparisonGates {
    /// Whether source lengths are close enough for a like-for-like check.
    pub full_run_frame_count_close: Smb1RunGate,
    /// Whether both runs applied the same startup state to the own core.
    pub applied_initial_state_match: Smb1RunGate,
    /// Whether embedded source-container hashes happen to match. This is
    /// audit evidence only and never blocks a clean-reset comparison.
    pub embedded_initial_state_match: Smb1RunGate,
    /// Compatibility alias for the applied-state gate.
    pub initial_state_provenance_match: Smb1RunGate,
    /// Whether the emulator executed frame counts remain close enough to
    /// investigate as the same full-run target.
    pub executed_frame_count_close: Smb1RunGate,
    /// Whether both reports prove the same final course identity.
    pub final_endpoint_match: Smb1RunGate,
    /// Whether both reports use the same frame handoff phase.
    pub frame_phase_match: Smb1RunGate,
    /// Whether both reports use the same SMB1 timing/classifier profile.
    pub profile_version_match: Smb1RunGate,
    /// Whether both reports prove a final clear.
    pub full_run_clear: Smb1RunGate,
    /// Strict full-run comparison gate.
    pub comparable: Smb1RunGate,
    /// Same as `comparable`, retained as the explicit completion flag.
    pub complete: Smb1RunGate,
}

/// Comparison of two full-run SMB1 timelines.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Smb1RunComparison {
    /// Stable comparison schema identifier.
    pub schema: &'static str,
    /// Comparison schema revision.
    pub schema_version: u32,
    /// ROM SHA-256 shared by both measurements.
    pub rom_sha256: String,
    /// Maru timeline.
    pub maru: Smb1RunTimeline,
    /// HappyLee timeline.
    pub happylee: Smb1RunTimeline,
    /// HappyLee final-clear frame minus Maru final-clear frame.
    pub happylee_minus_maru_clear_frames: Option<i64>,
    /// HappyLee source input-frame count minus Maru's count.
    pub happylee_minus_maru_input_frames: Option<i64>,
    /// HappyLee executed-input-frame count minus Maru's count.
    pub happylee_minus_maru_executed_frames: Option<i64>,
    /// Flattened full-run promotion gates retained as top-level JSON fields.
    #[serde(flatten)]
    pub gates: Smb1RunComparisonGates,
    /// Explanation when the comparison cannot establish a full-run result.
    pub comparison_warning: Option<String>,
}

/// Identity of a cloneable emulator checkpoint used for segmented validation.
///
/// The source hash binds the checkpoint to the verified baseline movie. The
/// state fingerprint covers every mutable emulator component needed for
/// deterministic continuation, plus the rendered framebuffer and recent bus
/// accesses retained by the clone.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Smb1CheckpointIdentity {
    /// Stable checkpoint identity schema.
    pub schema: &'static str,
    /// Checkpoint identity schema revision.
    pub schema_version: u32,
    /// Target ROM SHA-256.
    pub rom_sha256: String,
    /// Verified baseline source SHA-256.
    pub baseline_source_sha256: String,
    /// Absolute emulator frame at the checkpoint.
    pub frame: u64,
    /// SMB1 level selected for timing validation.
    pub target_level: Smb1LevelIdentity,
    /// Input legality policy used to create and continue the checkpoint.
    pub legality_mode: String,
    /// Deterministic fingerprint of the cloneable checkpoint.
    pub state_fingerprint: u64,
}

/// Inputs required to validate a candidate from a typed SMB1 checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Smb1SegmentOptions {
    /// Candidate's complete replay input-frame count.
    pub input_frames: usize,
    /// Target ROM SHA-256.
    pub rom_sha256: [u8; 32],
    /// Source SHA-256 used to create the baseline checkpoint.
    pub baseline_source_sha256: [u8; 32],
    /// Candidate replay/source SHA-256.
    pub source_sha256: [u8; 32],
    /// Input legality policy.
    pub legality_mode: LegalityMode,
    /// Selected SMB1 level.
    pub target_level: Smb1LevelIdentity,
    /// Milestone used as the candidate timing result.
    pub result_boundary: Smb1ResultBoundary,
    /// Verified checkpoint identity.
    pub checkpoint: Smb1CheckpointIdentity,
    /// Level-start milestone inherited from the clean-reset baseline.
    pub level_start_milestone: Smb1Milestone,
    /// Level-start state inherited from the clean-reset baseline.
    pub level_start_state: Smb1FrameState,
    /// Per-frame instruction safety bound.
    pub instruction_limit_per_frame: u64,
    /// Optional absolute frame at which an unfinished checkpoint candidate may
    /// stop being evaluated because it cannot beat the verified baseline.
    pub evaluation_bound_frame: Option<u64>,
}

/// One fixed-width snapshot of the SMB1 flag-exit gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Smb1ExitPhaseSnapshot {
    /// Exact instruction or frame boundary for this snapshot.
    pub milestone: Smb1Milestone,
    /// `StarFlagTaskControl` value.
    pub star_flag_task_control: u8,
    /// `Player_CollisionBits` value at this gate boundary.
    pub player_collision_bits: u8,
    /// Active star-flag object slot, when one is identifiable.
    pub star_flag_slot: Option<u8>,
    /// `EnemyIntervalTimer` for `star_flag_slot`.
    pub enemy_interval_timer: Option<u8>,
    /// Global 21-frame interval-timer phase.
    pub interval_timer_control: u8,
    /// Hundreds, tens, and ones digits of the displayed game timer.
    pub game_timer_digits: [u8; 3],
}

/// State at the first completed frame boundary after an observed flag-contact
/// write.
///
/// This deliberately keeps the instruction milestone and the later frame
/// boundary separate. A value that exists only between those two points is
/// instruction-transient and must not be used as a frame-boundary search
/// objective.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Smb1PostLatchSnapshot {
    /// Instruction boundary that wrote `FlagpoleCollisionYPos`.
    pub contact_write: Smb1Milestone,
    /// First completed frame boundary after `contact_write`.
    pub completed_frame: Smb1Milestone,
    /// Latched flagpole collision Y at the completed frame boundary.
    pub flagpole_collision_y: u8,
    /// Live `Player_Y_Position` at the completed frame boundary.
    pub player_y: u8,
    /// Live fractional vertical-force accumulator.
    pub player_y_move_force: u8,
    /// Player vertical speed at the completed frame boundary.
    pub player_y_speed: u8,
    /// Player collision bits at the completed frame boundary.
    pub player_collision_bits: u8,
    /// Engine subroutine at the completed frame boundary.
    pub engine_subroutine: u8,
    /// Persistent star-flag task value at the completed frame boundary.
    pub star_flag_task_control: u8,
}

/// Diagnostic evidence for the post-contact star-flag exit sequence.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct Smb1ExitPhaseEvidence {
    /// Gate state at flag contact.
    pub contact: Option<Smb1ExitPhaseSnapshot>,
    /// First completed-frame state after the observed contact write.
    pub completed_contact_frame: Option<Smb1PostLatchSnapshot>,
    /// First observation of `StarFlagTaskControl=1`.
    pub task1: Option<Smb1ExitPhaseSnapshot>,
    /// First observation of `StarFlagTaskControl=2`.
    pub task2: Option<Smb1ExitPhaseSnapshot>,
    /// First observation of `StarFlagTaskControl=3`.
    pub task3: Option<Smb1ExitPhaseSnapshot>,
    /// First observation of `StarFlagTaskControl=4`.
    pub task4: Option<Smb1ExitPhaseSnapshot>,
    /// First observation of `StarFlagTaskControl=5`.
    pub task5: Option<Smb1ExitPhaseSnapshot>,
    /// First observations of the star-flag object's interval timer values
    /// 5, 4, 3, 2, 1, and 0, in that order.
    pub enemy_interval_timer_decrements: [Option<Smb1ExitPhaseSnapshot>; 6],
    /// Gate state at the verified next-course load.
    pub course_transition: Option<Smb1ExitPhaseSnapshot>,
}

/// Exact CPU/PPU position of an internal SMB1 milestone.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct Smb1Milestone {
    /// PPU frame containing the instruction boundary.
    pub frame: u64,
    /// Cumulative CPU cycle at the instruction boundary.
    pub cpu_cycles: u64,
    /// Cumulative PPU dot at the instruction boundary.
    pub ppu_dots: u64,
    /// Current PPU scanline.
    pub ppu_scanline: u16,
    /// Current PPU dot.
    pub ppu_dot: u16,
    /// Cumulative completed CPU instructions.
    pub instruction: u64,
    /// Program counter of the instruction that produced the milestone.
    pub pc: u16,
}

/// Evidence retained for a typed SMB1 finish classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
// Keep the evidence flags flat: these names are part of the JSON contract used
// by timer, search, and AI consumers, and each flag answers a different
// fail-closed question.
#[allow(clippy::struct_excessive_bools)]
pub struct Smb1FinishEvidence {
    /// Classification selected by the internal evidence.
    pub variant: Smb1FinishVariant,
    /// Whether a write to `FlagpoleCollisionYPos` was observed on the bus.
    pub contact_write_observed: bool,
    /// Program counter of the contact write, when observed.
    pub contact_write_pc: u16,
    /// Value written to `FlagpoleCollisionYPos`, when observed.
    pub contact_write_value: u8,
    /// Milestone at which the contact or anomalous transition was observed.
    pub milestone: Smb1Milestone,
    /// Game-engine routine before the instruction.
    pub previous_engine_subroutine: u8,
    /// Player state before the instruction.
    pub previous_player_state: u8,
    /// Player page coordinate before the instruction.
    pub previous_player_page: u8,
    /// Player screen X coordinate before the instruction.
    pub previous_player_x: u8,
    /// Player screen Y coordinate before the instruction.
    pub previous_player_y: u8,
    /// Game-engine routine after the instruction.
    pub engine_subroutine: u8,
    /// Player state after the instruction.
    pub player_state: u8,
    /// Flagpole collision Y value after the instruction.
    pub flagpole_collision_y: u8,
    /// World number after the instruction.
    pub world_number: u8,
    /// Area number after the instruction.
    pub area_number: u8,
    /// Whether the observed evidence entered routine 4, the flagpole slide.
    pub entered_flagpole_slide: bool,
    /// Finer partial/full classification for a broad flagpole glitch.
    /// `None` means the finish is not a flagpole glitch.
    pub flagpole_glitch_kind: Option<Smb1FlagpoleGlitchKind>,
    /// Additive diagnostic label for proven or near-miss post-contact evidence.
    /// This never relaxes the strict `flagpole_glitch_kind` gate.
    pub post_contact_outcome: Smb1FlagpolePostContactOutcome,
    /// Whether the applicable glitch kind was confirmed by post-contact state.
    /// For non-contact finish variants this is true because no glitch kind
    /// applies; an unclassified contact remains false until it is proven.
    pub flagpole_glitch_kind_confirmed: bool,
    /// Player Y at the first observed entry into the end-level routine.
    pub flagpole_slide_exit_y: Option<u8>,
    /// Whether the post-contact verifier observed `GameEngineSubroutine=5`.
    pub entered_end_level_routine: bool,
    /// Number of completed post-contact frames with sustained rightward
    /// movement in the flagpole/end-level state.
    pub rightward_walk_frames_observed: u16,
    /// Number of completed post-contact frame-boundary samples retained.
    pub post_contact_frames_observed: u16,
    /// Whether the bounded post-contact proof reached a decisive state or cap.
    pub post_contact_verification_complete: bool,
    /// Whether the ROM reached the end-level task transition after contact.
    /// A high-Y no-walk observation without this fact remains bounded only.
    pub post_contact_completion_observed: bool,
    /// Whether damage/death or another invalidating terminal state was seen
    /// while the post-contact proof was in flight.
    pub post_contact_damage_or_death_observed: bool,
    /// Exact milestone at which the next course identity was loaded after a
    /// flag touch in a full-run timeline. This is deliberately separate from
    /// the contact milestone: contact starts the end-level sequence, while
    /// the course load is the authoritative completion boundary.
    pub course_transition_milestone: Option<Smb1Milestone>,
    /// Destination course loaded after the flag touch, when the transition
    /// could be paired unambiguously with this event.
    pub course_transition_course: Option<Smb1CourseIdentity>,
    /// Completed-frame interval from the contact milestone to the paired
    /// next-course transition. `None` means the full-run source did not prove
    /// a matching transition.
    pub frames_from_contact_to_course_transition: Option<u64>,
}

/// A compact SMB1 state sample at a frame boundary.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct Smb1FrameState {
    /// Completed emulator frame at the sample boundary.
    pub frame: u64,
    /// Cumulative CPU cycles at the sample boundary.
    pub cpu_cycles: u64,
    /// Cumulative PPU dots at the sample boundary.
    pub ppu_dots: u64,
    /// Current PPU scanline at the sample boundary.
    pub ppu_scanline: u16,
    /// Current PPU dot at the sample boundary.
    pub ppu_dot: u16,
    /// CPU program counter at the sample boundary.
    pub program_counter: u16,
    /// SMB1 frame-rule phase at the sample boundary.
    pub frame_rule: u8,
    /// SMB1 primary operation mode.
    pub operation_mode: u8,
    /// SMB1 operation subtask.
    pub operation_task: u8,
    /// SMB1 game-engine routine selector.
    pub engine_subroutine: u8,
    /// SMB1 player state.
    pub player_state: u8,
    /// Player page coordinate.
    pub player_page: u8,
    /// Player screen X coordinate.
    pub player_x: u8,
    /// Player screen Y coordinate.
    pub player_y: u8,
    /// Player page-high Y coordinate.
    pub player_y_high: u8,
    /// Lives remaining.
    ///
    /// Traced so an early end can be told apart from an ordinary game over
    /// without inference: lives falling to zero before the mode changes is a
    /// game over, and a mode change with lives in hand is something else.
    pub number_of_lives: u8,
    /// Player size: 0 is big, 1 is small.
    ///
    /// Traced because the search's objective is horizontal distance and a
    /// power-up gives no distance credit while collecting one costs a detour,
    /// so there is a clear mechanism for a route never taking one — and being
    /// small means every hit is fatal. Screenshots of a power-on run suggested
    /// it stays small for the whole game; this is what turns that into a
    /// measurement.
    pub player_size: u8,
    /// Player horizontal speed.
    pub player_x_speed: u8,
    /// Player vertical speed.
    pub player_y_speed: u8,
    /// Player fractional vertical-force accumulator.
    pub player_y_move_force: u8,
    /// Player collision bitfield.
    pub player_collision_bits: u8,
    /// Area type selected by the SMB1 level loader.
    pub area_type: u8,
    /// World number selected by the SMB1 level loader.
    pub world_number: u8,
    /// Level number selected by the SMB1 level loader.
    pub level_number: u8,
    /// Area/level number selected by the SMB1 level loader.
    pub area_number: u8,
    /// Camera left-edge X coordinate.
    pub screen_left_x: u8,
    /// Horizontal camera movement applied this frame.
    pub player_x_scroll: u8,
    /// Y coordinate latched at the flagpole collision.
    pub flagpole_collision_y: u8,
    /// SMB1 star-flag exit task at this frame boundary.
    pub star_flag_task_control: u8,
    /// SMB1 screen update task.
    pub screen_routine_task: u8,
    /// SMB1 screen update countdown.
    pub screen_timer: u8,
    /// SMB1's latched sprite-zero-hit flag.
    pub sprite0_hit_detect_flag: u8,
    /// PPUSTATUS at the sample boundary.
    pub ppu_status: u8,
    /// Cheap deterministic fingerprint of SMB1's 2 KiB CPU RAM at the sample
    /// boundary. This captures object state not practical to duplicate as
    /// individual SMB1 fields without hashing the whole emulator.
    #[serde(skip)]
    pub ram_fingerprint: Option<u64>,
}

/// A game-engine routine transition captured during an evidence run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Smb1RoutineTransition {
    /// Frame boundary containing the transition.
    pub frame: u64,
    /// Previous routine selector.
    pub from: u8,
    /// New routine selector.
    pub to: u8,
    /// Full internal state at the transition boundary.
    pub state: Smb1FrameState,
}

impl Smb1FrameState {
    /// Snapshot the typed SMB1 state without changing emulation state.
    #[must_use]
    pub fn from_machine(machine: &NesMachine) -> Self {
        Self::snapshot(machine, None)
    }

    /// Snapshot typed SMB1 state plus a frame-level CPU-RAM fingerprint.
    ///
    /// The fingerprint is intentionally opt-in because exact instruction-level
    /// timer observation calls [`Self::from_machine`] once per CPU step.
    #[must_use]
    pub fn from_machine_with_ram_fingerprint(machine: &NesMachine) -> Self {
        Self::snapshot(machine, Some(ram_fingerprint(&machine.state.ram)))
    }

    fn snapshot(machine: &NesMachine, ram_fingerprint: Option<u64>) -> Self {
        Self {
            frame: machine.state.ppu.frame,
            cpu_cycles: machine.state.timing.cpu_cycles,
            ppu_dots: machine.state.timing.ppu_dots,
            ppu_scanline: machine.state.ppu.scanline,
            ppu_dot: machine.state.ppu.dot,
            program_counter: machine.state.cpu.pc,
            frame_rule: machine.peek_cpu(FRAME_RULE),
            operation_mode: machine.peek_cpu(OPER_MODE),
            operation_task: machine.peek_cpu(OPER_MODE_TASK),
            engine_subroutine: machine.peek_cpu(GAME_ENGINE_SUBROUTINE),
            player_state: machine.peek_cpu(PLAYER_STATE),
            player_page: machine.peek_cpu(PLAYER_PAGE),
            player_x: machine.peek_cpu(PLAYER_X),
            player_y: machine.peek_cpu(PLAYER_Y),
            player_y_high: machine.peek_cpu(PLAYER_Y_HIGH),
            player_size: machine.peek_cpu(PLAYER_SIZE),
            number_of_lives: machine.peek_cpu(NUMBER_OF_LIVES),
            player_x_speed: machine.peek_cpu(PLAYER_X_SPEED),
            player_y_speed: machine.peek_cpu(PLAYER_Y_SPEED),
            player_y_move_force: machine.peek_cpu(PLAYER_Y_MOVE_FORCE),
            player_collision_bits: machine.peek_cpu(PLAYER_COLLISION_BITS),
            area_type: machine.peek_cpu(AREA_TYPE),
            world_number: machine.peek_cpu(WORLD_NUMBER),
            level_number: machine.peek_cpu(LEVEL_NUMBER),
            area_number: machine.peek_cpu(AREA_NUMBER),
            screen_left_x: machine.peek_cpu(SCREEN_LEFT_X),
            player_x_scroll: machine.peek_cpu(PLAYER_X_SCROLL),
            flagpole_collision_y: machine.peek_cpu(FLAGPOLE_COLLISION_Y),
            star_flag_task_control: machine.peek_cpu(STAR_FLAG_TASK_CONTROL),
            screen_routine_task: machine.peek_cpu(SCREEN_ROUTINE_TASK),
            screen_timer: machine.peek_cpu(SCREEN_TIMER),
            sprite0_hit_detect_flag: machine.peek_cpu(SPRITE0_HIT_DETECT_FLAG),
            ppu_status: machine.state.ppu.status,
            ram_fingerprint,
        }
    }

    fn in_level_engine(self) -> bool {
        self.operation_mode == 1 && self.operation_task == 3
    }

    fn world_position(self) -> u32 {
        (u32::from(self.player_page) << 8) | u32::from(self.player_x)
    }

    fn player_y_position(self) -> u16 {
        (u16::from(self.player_y_high) << 8) | u16::from(self.player_y)
    }

    /// Return the complete internal course identity represented by this state.
    #[must_use]
    pub const fn course_identity(self) -> Smb1CourseIdentity {
        Smb1CourseIdentity {
            world: self.world_number,
            level: self.level_number,
            area: self.area_number,
            area_type: self.area_type,
        }
    }

    fn is_level_start(self, previous: Self) -> bool {
        self.in_level_engine()
            && self.engine_subroutine == 7
            && !(previous.in_level_engine() && previous.engine_subroutine == 7)
    }

    fn has_initialized_course_identity(self) -> bool {
        self.course_identity().is_initialized()
    }

    fn is_flag_touch(self, previous: Self) -> bool {
        self.in_level_engine()
            && self.engine_subroutine == 4
            && self.player_state == 3
            && previous.engine_subroutine != 4
            && self.flagpole_collision_y != previous.flagpole_collision_y
    }
}

/// One fixed-width internal enemy-buffer slot, captured without rendered
/// pixels. Slot 5 is retained because the ROM uses it for special objects;
/// consumers must inspect `id` before treating it as an ordinary enemy.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct Smb1EnemySlotState {
    /// Zero-based ROM enemy-buffer slot.
    pub slot: u8,
    /// Whether `Enemy_Flag` is nonzero for this slot.
    pub active: bool,
    /// ROM object identifier from `Enemy_ID`.
    pub id: u8,
    /// ROM object state from `Enemy_State`.
    pub state: u8,
    /// ROM collision latch from `Enemy_CollisionBits`.
    pub collision_bits: u8,
    /// Absolute page coordinate.
    pub page: u8,
    /// Screen X coordinate.
    pub x: u8,
    /// High byte of the absolute Y coordinate.
    pub y_high: u8,
    /// Screen Y coordinate.
    pub y: u8,
    /// Horizontal speed byte.
    pub x_speed: u8,
    /// Vertical speed byte; bit 7 is the two's-complement sign.
    pub y_speed: u8,
    /// Renderer-relative X coordinate.
    pub relative_x: u8,
    /// Renderer-relative Y coordinate.
    pub relative_y: u8,
}

/// Compact object evidence at a trace, waypoint, or endpoint boundary.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct Smb1ObjectEvidence {
    /// Fixed-width active/identifier/position table for all ROM enemy slots.
    pub enemy_slots: [Smb1EnemySlotState; SMB1_ENEMY_SLOT_COUNT],
    /// Bit mask of nonzero `Enemy_Flag` slots.
    pub active_enemy_mask: u8,
    /// Bit mask of active `FlyingCheepCheep` slots.
    pub flying_cheep_cheep_mask: u8,
    /// For flying-fish slots, bit 1 means the vertical speed byte is negative.
    pub flying_cheep_cheep_negative_y_speed_mask: u8,
    /// Bit mask of active fish whose ROM collision latch has its contact bit.
    /// This is a current-state latch, not by itself a new-hit event.
    pub flying_cheep_cheep_collision_mask: u8,
    /// Bit mask of active fish whose ROM state has the defeated/stomp bit.
    pub flying_cheep_cheep_defeated_mask: u8,
}

/// Transition evidence for a flying-fish interaction between two adjacent
/// own-core boundaries.
///
/// The ROM's object table is sampled at boundaries, so a current collision
/// latch alone cannot prove that a hit happened on the immediately preceding
/// frame. The rising masks below are deliberately separate from the current
/// object masks and require the same fish slot to be present on both sides.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct Smb1FishHitEvidence {
    /// Fish slots whose collision latch contact bit rose at this transition.
    pub collision_bit_rising_mask: u8,
    /// Fish slots whose defeated-state bit rose at this transition.
    pub defeated_state_rising_mask: u8,
    /// Fish slots with an accepted collision, a new defeated state, and the
    /// ROM's player stomp bounce.
    pub stomp_mask: u8,
    /// Fish slots with an accepted collision that was not proven to be a stomp.
    pub collision_without_stomp_mask: u8,
    /// Whether the player acquired the ROM's ordinary stomp bounce speed.
    pub stomp_bounce_observed: bool,
}

impl Smb1FishHitEvidence {
    /// Whether the transition contains an accepted fish collision.
    #[must_use]
    pub const fn collision_observed(self) -> bool {
        self.collision_bit_rising_mask != 0
    }

    /// Whether the transition proves a fish stomp rather than only a contact.
    #[must_use]
    pub const fn stomp_observed(self) -> bool {
        self.stomp_mask != 0
    }
}

/// One bounded fish interaction transition observed during a timing run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Smb1FishInteractionEvent {
    /// Absolute own-core frame boundary at which the transition was observed.
    pub frame: u64,
    /// Fish slots whose ROM collision latch rose.
    pub collision_bit_rising_mask: u8,
    /// Fish slots whose defeated-state bit rose.
    pub defeated_state_rising_mask: u8,
    /// Fish slots for which the collision was proven to be a stomp.
    pub stomp_mask: u8,
    /// Fish slots with a collision that was not proven to be a stomp.
    pub collision_without_stomp_mask: u8,
    /// Whether the ROM's player stomp bounce was observed at this transition.
    pub stomp_bounce_observed: bool,
}

/// Bounded aggregate evidence for fish interactions during one replay or
/// checkpoint continuation.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct Smb1FishInteractionSummary {
    /// Number of rising fish collision-latch transitions observed.
    pub collision_event_count: u32,
    /// Number of rising fish defeated-state transitions observed.
    pub defeated_state_event_count: u32,
    /// Number of transitions proven to be fish stomps.
    pub stomp_event_count: u32,
    /// Number of collision transitions not proven to be stomps.
    pub collision_without_stomp_event_count: u32,
    /// Union of fish slots involved in a collision-latch transition.
    pub collision_slot_mask: u8,
    /// Union of fish slots involved in a defeated-state transition.
    pub defeated_slot_mask: u8,
    /// Union of fish slots involved in a proven stomp.
    pub stomp_slot_mask: u8,
    /// Whether more transitions occurred than the bounded event list retains.
    pub events_truncated: bool,
    /// First bounded set of exact transition records.
    pub events: Vec<Smb1FishInteractionEvent>,
}

impl Smb1FishInteractionSummary {
    fn observe(&mut self, frame: u64, evidence: Smb1FishHitEvidence) {
        if evidence.collision_bit_rising_mask == 0 && evidence.defeated_state_rising_mask == 0 {
            return;
        }
        if evidence.collision_observed() {
            self.collision_event_count = self.collision_event_count.saturating_add(1);
            self.collision_slot_mask |= evidence.collision_bit_rising_mask;
        }
        if evidence.defeated_state_rising_mask != 0 {
            self.defeated_state_event_count = self.defeated_state_event_count.saturating_add(1);
            self.defeated_slot_mask |= evidence.defeated_state_rising_mask;
        }
        if evidence.stomp_observed() {
            self.stomp_event_count = self.stomp_event_count.saturating_add(1);
            self.stomp_slot_mask |= evidence.stomp_mask;
        }
        if evidence.collision_without_stomp_mask != 0 {
            self.collision_without_stomp_event_count =
                self.collision_without_stomp_event_count.saturating_add(1);
        }
        if self.events.len() < MAX_SMB1_FISH_INTERACTION_EVENTS {
            self.events.push(Smb1FishInteractionEvent {
                frame,
                collision_bit_rising_mask: evidence.collision_bit_rising_mask,
                defeated_state_rising_mask: evidence.defeated_state_rising_mask,
                stomp_mask: evidence.stomp_mask,
                collision_without_stomp_mask: evidence.collision_without_stomp_mask,
                stomp_bounce_observed: evidence.stomp_bounce_observed,
            });
        } else {
            self.events_truncated = true;
        }
    }
}

/// Compare adjacent typed/object samples using the SMB1 collision semantics.
#[must_use]
pub fn smb1_fish_hit_evidence(
    previous_state: Smb1FrameState,
    previous_objects: Smb1ObjectEvidence,
    current_state: Smb1FrameState,
    current_objects: Smb1ObjectEvidence,
) -> Smb1FishHitEvidence {
    let same_fish_slots =
        previous_objects.flying_cheep_cheep_mask & current_objects.flying_cheep_cheep_mask;
    let collision_bit_rising_mask = same_fish_slots
        & current_objects.flying_cheep_cheep_collision_mask
        & !previous_objects.flying_cheep_cheep_collision_mask;
    let defeated_state_rising_mask = same_fish_slots
        & current_objects.flying_cheep_cheep_defeated_mask
        & !previous_objects.flying_cheep_cheep_defeated_mask;
    let stomp_bounce_observed = current_state.player_y_speed == PLAYER_STOMP_BOUNCE_SPEED
        && previous_state.player_y_speed != PLAYER_STOMP_BOUNCE_SPEED;
    let stomp_mask = if stomp_bounce_observed {
        collision_bit_rising_mask & defeated_state_rising_mask
    } else {
        0
    };
    Smb1FishHitEvidence {
        collision_bit_rising_mask,
        defeated_state_rising_mask,
        stomp_mask,
        collision_without_stomp_mask: collision_bit_rising_mask & !stomp_mask,
        stomp_bounce_observed,
    }
}

impl Smb1ObjectEvidence {
    /// Capture the verified fixed-width enemy object table from CPU RAM.
    #[must_use]
    pub fn from_machine(machine: &NesMachine) -> Self {
        let mut enemy_slots = [Smb1EnemySlotState::default(); SMB1_ENEMY_SLOT_COUNT];
        let mut active_enemy_mask = 0_u8;
        let mut flying_cheep_cheep_mask = 0_u8;
        let mut flying_cheep_cheep_negative_y_speed_mask = 0_u8;
        let mut flying_cheep_cheep_collision_mask = 0_u8;
        let mut flying_cheep_cheep_defeated_mask = 0_u8;
        for (slot, captured) in enemy_slots.iter_mut().enumerate() {
            let offset = u16::try_from(slot).unwrap_or_default();
            let active = machine.peek_cpu(ENEMY_FLAG.saturating_add(offset)) != 0;
            let id = machine.peek_cpu(ENEMY_ID.saturating_add(offset));
            let state = machine.peek_cpu(ENEMY_STATE.saturating_add(offset));
            let collision_bits = machine.peek_cpu(ENEMY_COLLISION_BITS.saturating_add(offset));
            let y_speed = machine.peek_cpu(ENEMY_Y_SPEED.saturating_add(offset));
            let slot_bit = 1_u8 << slot;
            if active {
                active_enemy_mask |= slot_bit;
            }
            if active && id == FLYING_CHEEP_CHEEP_ID {
                flying_cheep_cheep_mask |= slot_bit;
                if y_speed & 0x80 != 0 {
                    flying_cheep_cheep_negative_y_speed_mask |= slot_bit;
                }
                if collision_bits & ENEMY_COLLISION_CONTACT_BIT != 0 {
                    flying_cheep_cheep_collision_mask |= slot_bit;
                }
                if state & ENEMY_DEFEATED_STATE_BIT != 0 {
                    flying_cheep_cheep_defeated_mask |= slot_bit;
                }
            }
            *captured = Smb1EnemySlotState {
                slot: u8::try_from(slot).unwrap_or_default(),
                active,
                id,
                state,
                collision_bits,
                page: machine.peek_cpu(ENEMY_PAGE.saturating_add(offset)),
                x: machine.peek_cpu(ENEMY_X.saturating_add(offset)),
                y_high: machine.peek_cpu(ENEMY_Y_HIGH.saturating_add(offset)),
                y: machine.peek_cpu(ENEMY_Y.saturating_add(offset)),
                x_speed: machine.peek_cpu(ENEMY_X_SPEED.saturating_add(offset)),
                y_speed,
                relative_x: machine.peek_cpu(ENEMY_REL_X.saturating_add(offset)),
                relative_y: machine.peek_cpu(ENEMY_REL_Y.saturating_add(offset)),
            };
        }
        Self {
            enemy_slots,
            active_enemy_mask,
            flying_cheep_cheep_mask,
            flying_cheep_cheep_negative_y_speed_mask,
            flying_cheep_cheep_collision_mask,
            flying_cheep_cheep_defeated_mask,
        }
    }

    /// Whether at least one active flying fish is present.
    #[must_use]
    pub const fn has_flying_cheep_cheep(self) -> bool {
        self.flying_cheep_cheep_mask != 0
    }
}

/// Fixed-width internal signature used to preserve alternate hotspot
/// topologies during bounded beam/frontier pruning.
#[derive(Debug, Clone, Copy, Default, Hash, PartialEq, Eq, Serialize)]
pub struct Smb1HotspotSignature {
    /// Current SMB1 operation mode and task.
    pub operation_mode: u8,
    /// Current SMB1 operation subtask.
    pub operation_task: u8,
    /// Current game-engine routine and player state.
    pub engine_subroutine: u8,
    /// Current player state byte.
    pub player_state: u8,
    /// Current internal course identity.
    pub world_number: u8,
    /// Current internal level number.
    pub level_number: u8,
    /// Current internal area number.
    pub area_number: u8,
    /// Current loaded area type.
    pub area_type: u8,
    /// Coarse absolute player/camera positions.
    pub player_world_x_bucket: u16,
    /// Coarse absolute player Y position.
    pub player_y_bucket: u16,
    /// Coarse camera-left position.
    pub screen_left_x_bucket: u8,
    /// Object topology and flying-fish motion sign.
    pub active_enemy_mask: u8,
    /// Active flying-fish slot mask.
    pub flying_cheep_cheep_mask: u8,
    /// Negative vertical-speed mask for active flying-fish slots.
    pub flying_cheep_cheep_negative_y_speed_mask: u8,
    /// Current fish collision-latch mask, retained for hotspot diversity.
    pub flying_cheep_cheep_collision_mask: u8,
    /// Current fish defeated-state mask, retained for hotspot diversity.
    pub flying_cheep_cheep_defeated_mask: u8,
    /// Coarse renderer-relative X position of the first active fish.
    pub flying_cheep_cheep_relative_x_bucket: u8,
    /// Coarse renderer-relative Y position of the first active fish.
    pub flying_cheep_cheep_relative_y_bucket: u8,
}

/// A bounded internal waypoint profile. The first profile is intentionally
/// structural: it detects a flying fish in the selected course and leaves the
/// pipe relationship to the reported positions/object table for analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Smb1WaypointProfile {
    /// An active FlyingCheepCheep object is present in the selected level.
    FlyingCheepCheep {
        /// Course selector in which the waypoint is valid.
        target_level: Smb1LevelIdentity,
    },
    /// A real level-data pointer selector at a selected course boundary.
    ///
    /// This is the Route B search contract. The course identity and raw
    /// `AreaPointer` byte must agree at the same deterministic frame boundary;
    /// a direct RAM seed remains outside this profile and outside acceptance.
    RamAreaPointer {
        /// Course selector in which the pointer is valid.
        target_level: Smb1LevelIdentity,
        /// Expected raw `AreaPointer` byte.
        area_pointer: u8,
    },
    /// A low-looking flag contact whose completed contact frame already has
    /// the live Y/task state that skips the ordinary partial-glitch walk.
    FlagpolePostLatch {
        /// Course selector in which the contact is valid.
        target_level: Smb1LevelIdentity,
        /// Required `FlagpoleCollisionYPos` latch.
        contact_y: u8,
        /// Minimum live `Player_Y_Position` at the frame boundary.
        min_player_y: u8,
    },
    /// A completed flagpole state whose end-level gate is already open.
    ///
    /// `PlayerEndLevel` starts the castle task when bit zero of
    /// `Player_CollisionBits` is clear. This profile deliberately does not
    /// constrain contact height so it can discover a third flagpole phenotype
    /// rather than merely reproduce a known full-glitch Y coordinate.
    FlagpoleGateOpen {
        /// Course selector in which the contact is valid.
        target_level: Smb1LevelIdentity,
    },
}

/// One instruction-level observation of an SMB1 waypoint.
///
/// The ordinary search progress is sampled at frame boundaries. Route B also
/// needs this fixed-width record because the minus-world course identity and
/// its qualifying `AreaPointer` can exist only briefly while the transition
/// and parser run inside one frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Smb1WaypointHit {
    /// Zero-based replacement-window frame containing the instruction.
    pub replacement_frame: usize,
    /// Own-core instruction counter after the instruction.
    pub instruction_index: u64,
    /// CPU cycle count after the instruction.
    pub cpu_cycles: u64,
    /// Absolute PPU frame containing the instruction.
    pub ppu_frame: u64,
    /// PPU scanline after the instruction.
    pub scanline: u16,
    /// PPU dot after the instruction.
    pub dot: u16,
    /// CPU PC before the instruction.
    pub source_pc: u16,
    /// Semantic CPU PC after the instruction.
    pub target_pc: u16,
    /// Actual CPU PC after wrapper-level interrupt handling.
    pub boundary_pc: u16,
    /// SMB1 world byte at the instruction boundary.
    pub world_number: u8,
    /// SMB1 level byte at the instruction boundary.
    pub level_number: u8,
    /// SMB1 area byte at the instruction boundary.
    pub area_number: u8,
    /// SMB1 area-type byte at the instruction boundary.
    pub area_type: u8,
    /// SMB1 `AreaPointer` byte at the instruction boundary.
    pub area_pointer: u8,
    /// SMB1 operation mode at the instruction boundary.
    pub operation_mode: u8,
    /// SMB1 operation task at the instruction boundary.
    pub operation_task: u8,
    /// SMB1 engine subroutine at the instruction boundary.
    pub engine_subroutine: u8,
    /// SMB1 player state at the instruction boundary.
    pub player_state: u8,
    /// SMB1 frame-rule byte at the instruction boundary.
    pub frame_rule: u8,
}

impl Smb1WaypointProfile {
    /// Construct the first final-castle fish/pipe hypothesis profile.
    #[must_use]
    pub const fn flying_cheep_cheep(target_level: Smb1LevelIdentity) -> Self {
        Self::FlyingCheepCheep { target_level }
    }

    /// Construct a Route B raw-`AreaPointer` waypoint.
    #[must_use]
    pub const fn ram_area_pointer(target_level: Smb1LevelIdentity, area_pointer: u8) -> Self {
        Self::RamAreaPointer {
            target_level,
            area_pointer,
        }
    }

    /// Construct a completed-contact-frame flagpole waypoint.
    #[must_use]
    pub const fn flagpole_post_latch(
        target_level: Smb1LevelIdentity,
        contact_y: u8,
        min_player_y: u8,
    ) -> Self {
        Self::FlagpolePostLatch {
            target_level,
            contact_y,
            min_player_y,
        }
    }

    /// Construct a completed flagpole state with collision bit zero clear.
    #[must_use]
    pub const fn flagpole_gate_open(target_level: Smb1LevelIdentity) -> Self {
        Self::FlagpoleGateOpen { target_level }
    }

    /// Return whether this profile matches the supplied typed state/object
    /// evidence at a single deterministic boundary. A RAM-pointer profile
    /// intentionally fails closed without its raw pointer observation;
    /// callers evaluating a machine use [`Self::matches_with_area_pointer`].
    #[must_use]
    pub fn matches(self, state: Smb1FrameState, objects: Smb1ObjectEvidence) -> bool {
        self.matches_with_area_pointer(state, objects, None)
    }

    /// Return whether this profile matches typed evidence plus an optional raw
    /// `AreaPointer` observation at one deterministic boundary.
    #[must_use]
    pub fn matches_with_area_pointer(
        self,
        state: Smb1FrameState,
        objects: Smb1ObjectEvidence,
        area_pointer: Option<u8>,
    ) -> bool {
        match self {
            Self::FlyingCheepCheep { target_level } => {
                state.world_number == target_level.world
                    && state.area_number == target_level.area
                    && state.in_level_engine()
                    && objects.has_flying_cheep_cheep()
            }
            Self::RamAreaPointer {
                target_level,
                area_pointer: expected,
            } => {
                state.world_number == target_level.world
                    && state.area_number == target_level.area
                    && state.in_level_engine()
                    && area_pointer == Some(expected)
            }
            Self::FlagpolePostLatch {
                target_level,
                contact_y,
                min_player_y,
            } => {
                state.world_number == target_level.world
                    && state.area_number == target_level.area
                    && state.in_level_engine()
                    && state.engine_subroutine == 5
                    && state.flagpole_collision_y == contact_y
                    && (state.player_y >= min_player_y || state.star_flag_task_control >= 2)
            }
            Self::FlagpoleGateOpen { target_level } => {
                state.world_number == target_level.world
                    && state.area_number == target_level.area
                    && state.in_level_engine()
                    && state.engine_subroutine == 5
                    && state.flagpole_collision_y != 0
                    && state.player_collision_bits & 1 == 0
            }
        }
    }

    fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::RamAreaPointer { .. }
                | Self::FlagpolePostLatch { .. }
                | Self::FlagpoleGateOpen { .. }
        )
    }

    /// Match a Route B waypoint at an instruction boundary. The instruction
    /// observer has no object snapshot, so profiles that require object
    /// evidence fail closed without rebuilding that evidence on the hot path.
    #[must_use]
    pub fn matches_instruction_state(self, state: Smb1FrameState, area_pointer: u8) -> bool {
        match self {
            Self::FlagpolePostLatch { .. } | Self::FlagpoleGateOpen { .. } => false,
            _ => self.matches_with_area_pointer(
                state,
                Smb1ObjectEvidence::default(),
                Some(area_pointer),
            ),
        }
    }

    /// Return a bounded ordering heuristic for a Route B waypoint.
    ///
    /// The byte differences are deliberately diagnostic rather than a claim
    /// that world, area, and pointer values form an ordinal geometry. The
    /// small fixed weights make this a low-priority routing nudge beneath the
    /// normal position/speed terms; the exact matched waypoint remains the
    /// only terminal objective.
    fn route_distance_penalty(self, state: Smb1FrameState, area_pointer: u8) -> u64 {
        match self {
            Self::FlyingCheepCheep { .. } => 0,
            Self::RamAreaPointer {
                target_level,
                area_pointer: expected,
            } => {
                u64::from(state.world_number.abs_diff(target_level.world))
                    * SMB1_WAYPOINT_WORLD_DISTANCE_WEIGHT
                    + u64::from(state.area_number.abs_diff(target_level.area))
                        * SMB1_WAYPOINT_AREA_DISTANCE_WEIGHT
                    + u64::from(area_pointer.abs_diff(expected))
                        * SMB1_WAYPOINT_POINTER_DISTANCE_WEIGHT
            }
            Self::FlagpolePostLatch {
                contact_y,
                min_player_y,
                ..
            } => {
                let latch_penalty = if state.flagpole_collision_y == contact_y {
                    0
                } else {
                    SMB1_POST_LATCH_LATCH_MISMATCH_PENALTY
                };
                let live_y_penalty = u64::from(min_player_y.saturating_sub(state.player_y))
                    * SMB1_POST_LATCH_Y_DISTANCE_WEIGHT;
                let task_penalty = u64::from(2_u8.saturating_sub(state.star_flag_task_control))
                    * SMB1_POST_LATCH_TASK_DISTANCE_WEIGHT;
                latch_penalty + live_y_penalty + task_penalty
            }
            Self::FlagpoleGateOpen { .. } => {
                let engine_penalty = u64::from(state.engine_subroutine.abs_diff(5))
                    * SMB1_FLAGPOLE_GATE_ENGINE_DISTANCE_WEIGHT;
                let latch_penalty = if state.flagpole_collision_y == 0 {
                    SMB1_FLAGPOLE_GATE_LATCH_MISSING_PENALTY
                } else {
                    0
                };
                let gate_penalty = if state.player_collision_bits & 1 == 0 {
                    0
                } else {
                    SMB1_FLAGPOLE_GATE_CLOSED_PENALTY
                };
                engine_penalty + latch_penalty + gate_penalty
            }
        }
    }
}

/// Build a hotspot signature from already captured fixed-size evidence.
#[must_use]
pub fn smb1_hotspot_signature_from_evidence(
    state: Smb1FrameState,
    objects: Smb1ObjectEvidence,
) -> Smb1HotspotSignature {
    let (relative_x, relative_y) = objects
        .enemy_slots
        .iter()
        .find(|slot| slot.active && slot.id == FLYING_CHEEP_CHEEP_ID)
        .map_or((u8::MAX, u8::MAX), |slot| {
            (slot.relative_x / 8, slot.relative_y / 8)
        });
    Smb1HotspotSignature {
        operation_mode: state.operation_mode,
        operation_task: state.operation_task,
        engine_subroutine: state.engine_subroutine,
        player_state: state.player_state,
        world_number: state.world_number,
        level_number: state.level_number,
        area_number: state.area_number,
        area_type: state.area_type,
        player_world_x_bucket: u16::try_from(state.world_position() / 16).unwrap_or(u16::MAX),
        player_y_bucket: state.player_y_position() / 16,
        screen_left_x_bucket: state.screen_left_x / 16,
        active_enemy_mask: objects.active_enemy_mask,
        flying_cheep_cheep_mask: objects.flying_cheep_cheep_mask,
        flying_cheep_cheep_negative_y_speed_mask: objects.flying_cheep_cheep_negative_y_speed_mask,
        flying_cheep_cheep_collision_mask: objects.flying_cheep_cheep_collision_mask,
        flying_cheep_cheep_defeated_mask: objects.flying_cheep_cheep_defeated_mask,
        flying_cheep_cheep_relative_x_bucket: relative_x,
        flying_cheep_cheep_relative_y_bucket: relative_y,
    }
}

/// Capture the allocation-free hotspot signature used by search diversity.
#[must_use]
pub fn smb1_hotspot_signature(machine: &NesMachine) -> Smb1HotspotSignature {
    let state = Smb1FrameState::from_machine(machine);
    let objects = Smb1ObjectEvidence::from_machine(machine);
    smb1_hotspot_signature_from_evidence(state, objects)
}

/// Build a typed identity for an already verified baseline checkpoint.
#[must_use]
pub fn smb1_checkpoint_identity(
    machine: &NesMachine,
    rom_sha256: &[u8; 32],
    baseline_source_sha256: &[u8; 32],
    target_level: Smb1LevelIdentity,
    legality_mode: LegalityMode,
) -> Smb1CheckpointIdentity {
    Smb1CheckpointIdentity {
        schema: "nes-smb1-checkpoint",
        schema_version: 1,
        rom_sha256: hex_bytes(rom_sha256),
        baseline_source_sha256: hex_bytes(baseline_source_sha256),
        frame: machine.state.ppu.frame,
        target_level,
        legality_mode: legality_name(legality_mode).to_string(),
        state_fingerprint: state_fingerprint(machine),
    }
}

/// Stable per-frame SMB1 input palette used by the first record-search slice.
///
/// The palette covers every A/B combination with one legal D-pad direction
/// state: no direction, horizontal only, vertical only, or one horizontal and
/// one vertical direction. Start/Select are intentionally excluded because
/// they are not gameplay actions in this search profile. All entries are legal
/// under the physical controller policy and the order is part of deterministic
/// search expansion and report reproducibility.
pub const SMB1_SEARCH_PALETTE_SIZE: usize = 36;

/// Return the stable, legal SMB1 gameplay action palette.
#[must_use]
pub fn smb1_search_candidates() -> Vec<FrameInput> {
    const DIRECTIONS: [u8; 9] = [
        ControllerButton::RIGHT,
        ControllerButton::RIGHT | ControllerButton::DOWN,
        ControllerButton::RIGHT | ControllerButton::UP,
        0,
        ControllerButton::DOWN,
        ControllerButton::UP,
        ControllerButton::LEFT,
        ControllerButton::LEFT | ControllerButton::DOWN,
        ControllerButton::LEFT | ControllerButton::UP,
    ];
    const ACTIONS: [u8; 4] = [
        ControllerButton::A | ControllerButton::B,
        ControllerButton::B,
        ControllerButton::A,
        0,
    ];

    let mut candidates = Vec::with_capacity(SMB1_SEARCH_PALETTE_SIZE);
    for direction in DIRECTIONS {
        for action in ACTIONS {
            candidates.push(FrameInput::new(direction | action, 0));
        }
    }
    candidates
}

/// Internal progress evidence used by the SMB1 search heuristic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Smb1SearchProgress {
    /// Selected target world.
    pub target_world: u8,
    /// Selected target area.
    pub target_area: u8,
    /// Current internal world.
    pub world: u8,
    /// Current internal area.
    pub area: u8,
    /// Raw SMB1 `AreaPointer` byte at the same boundary.
    pub area_pointer: u8,
    /// Whether the machine is in SMB1's active level engine.
    pub in_level_engine: bool,
    /// Combined page/X forward position used for ranking.
    pub world_position: u32,
    /// Current horizontal speed byte.
    pub horizontal_speed: u8,
    /// Current frame-rule phase.
    pub frame_rule: u8,
    /// Current engine routine selector.
    pub engine_subroutine: u8,
    /// Current player state byte.
    pub player_state: u8,
    /// Live player Y at this search boundary.
    pub player_y: u8,
    /// Live player vertical speed at this search boundary.
    pub player_y_speed: u8,
    /// Live fractional vertical-force accumulator.
    pub player_y_move_force: u8,
    /// Player collision bits at this search boundary.
    pub player_collision_bits: u8,
    /// Flagpole collision latch at this search boundary.
    pub flagpole_collision_y: u8,
    /// Persistent star-flag task at this search boundary.
    pub star_flag_task_control: u8,
    /// Current active-fish collision-latch slots. This is a latch snapshot,
    /// not a transition-level hit proof.
    pub flying_fish_collision_mask: u8,
    /// Current active-fish defeated/stomp-state slots.
    pub flying_fish_defeated_mask: u8,
    /// Primary scalar score before any baseline-relative tie-break.
    pub primary_score: u64,
    /// Same-frame distance from the verified baseline trajectory, when one
    /// was supplied to the objective.
    pub baseline_distance: Option<u64>,
    /// Scalar score; lower is better for the generic search API.
    pub score: u64,
    /// Optional internal waypoint profile evaluated at this boundary.
    pub waypoint_profile: Option<Smb1WaypointProfile>,
    /// Whether the configured waypoint matched at this boundary.
    pub waypoint_matched: bool,
    /// Fixed-width internal signature used for rare-route retention.
    pub hotspot_signature: Smb1HotspotSignature,
}

/// Deterministic SMB1 heuristic used for bounded baseline-window search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Smb1SearchObjective {
    /// World/area that must remain active for the local search.
    pub target_level: Smb1LevelIdentity,
    /// Optional internal waypoint to prioritize without using pixels.
    pub waypoint: Option<Smb1WaypointProfile>,
}

impl Smb1SearchObjective {
    /// Construct an objective for one internal SMB1 level identity.
    #[must_use]
    pub const fn new(target_level: Smb1LevelIdentity) -> Self {
        Self {
            target_level,
            waypoint: None,
        }
    }

    /// Construct an objective with a bounded internal waypoint profile.
    #[must_use]
    pub const fn with_waypoint(
        target_level: Smb1LevelIdentity,
        waypoint: Smb1WaypointProfile,
    ) -> Self {
        Self {
            target_level,
            waypoint: Some(waypoint),
        }
    }

    /// Return lower-is-better progress for the generic search function.
    #[must_use]
    pub fn score(self, machine: &NesMachine) -> u64 {
        self.progress(machine).score
    }

    /// Return a baseline-relative score for a same-frame internal state.
    #[must_use]
    pub fn score_with_reference(
        self,
        machine: &NesMachine,
        reference: Option<&Smb1FrameState>,
    ) -> u64 {
        self.progress_with_reference(machine, reference).score
    }

    /// Return the typed state used to explain the score to humans and AI.
    #[must_use]
    pub fn progress(self, machine: &NesMachine) -> Smb1SearchProgress {
        self.progress_with_reference(machine, None)
    }

    /// Return typed progress with an optional same-frame baseline reference.
    #[must_use]
    pub fn progress_with_reference(
        self,
        machine: &NesMachine,
        reference: Option<&Smb1FrameState>,
    ) -> Smb1SearchProgress {
        let state = reference.map_or_else(
            || Smb1FrameState::from_machine(machine),
            |_| Smb1FrameState::from_machine_with_ram_fingerprint(machine),
        );
        let objects = Smb1ObjectEvidence::from_machine(machine);
        self.progress_from_state_and_objects(
            state,
            objects,
            machine.peek_cpu(AREA_POINTER),
            reference,
        )
    }

    fn progress_from_state_and_objects(
        self,
        state: Smb1FrameState,
        objects: Smb1ObjectEvidence,
        area_pointer: u8,
        reference: Option<&Smb1FrameState>,
    ) -> Smb1SearchProgress {
        let world_matches = state.world_number == self.target_level.world
            && state.area_number == self.target_level.area;
        let in_level_engine = state.in_level_engine();
        let world_position = state.world_position();
        let bounded_position = world_position.min(u32::from(u16::MAX));
        let position_penalty = u64::from(u16::MAX) - u64::from(bounded_position);
        let level_penalty = if world_matches { 0 } else { 1_000_000_000 };
        let engine_penalty = if in_level_engine { 0 } else { 100_000_000 };
        let death_penalty = if state.engine_subroutine == 11 {
            50_000_000
        } else {
            0
        };
        let speed_penalty = u64::from(u8::MAX - state.player_x_speed) * 4;
        let route_distance_penalty = self.waypoint.map_or(0, |waypoint| {
            waypoint.route_distance_penalty(state, area_pointer)
        });
        let waypoint_matched = self.waypoint.is_some_and(|waypoint| {
            waypoint.matches_with_area_pointer(state, objects, Some(area_pointer))
        });
        let terminal_waypoint_matched =
            waypoint_matched && self.waypoint.is_some_and(Smb1WaypointProfile::is_terminal);
        let waypoint_penalty = if self.waypoint.is_some() && !waypoint_matched {
            100_000_000
        } else {
            0
        };
        let primary_score = if terminal_waypoint_matched {
            0
        } else {
            level_penalty
                + engine_penalty
                + death_penalty
                + route_distance_penalty
                + waypoint_penalty
                + position_penalty * 1024
                + speed_penalty
                + u64::from(state.frame_rule)
        };
        let baseline_distance =
            reference.map(|reference| smb1_baseline_distance(state, *reference));
        // A matched Route B waypoint is an exact terminal objective. Do not
        // let the optional baseline-distance tie-breaker turn an exact hit
        // back into a nonzero target score.
        let score = if terminal_waypoint_matched {
            0
        } else {
            baseline_distance.map_or(primary_score, |distance| {
                compose_smb1_search_score(primary_score, distance)
            })
        };
        Smb1SearchProgress {
            target_world: self.target_level.world,
            target_area: self.target_level.area,
            world: state.world_number,
            area: state.area_number,
            area_pointer,
            in_level_engine,
            world_position,
            horizontal_speed: state.player_x_speed,
            frame_rule: state.frame_rule,
            engine_subroutine: state.engine_subroutine,
            player_state: state.player_state,
            player_y: state.player_y,
            player_y_speed: state.player_y_speed,
            player_y_move_force: state.player_y_move_force,
            player_collision_bits: state.player_collision_bits,
            flagpole_collision_y: state.flagpole_collision_y,
            star_flag_task_control: state.star_flag_task_control,
            flying_fish_collision_mask: objects.flying_cheep_cheep_collision_mask,
            flying_fish_defeated_mask: objects.flying_cheep_cheep_defeated_mask,
            primary_score,
            baseline_distance,
            score,
            waypoint_profile: self.waypoint,
            waypoint_matched,
            hotspot_signature: smb1_hotspot_signature_from_evidence(state, objects),
        }
    }
}

fn compose_smb1_search_score(primary_score: u64, baseline_distance: u64) -> u64 {
    primary_score
        .saturating_mul(SMB1_SEARCH_SCORE_RADIX)
        .saturating_add(baseline_distance.min(SMB1_SEARCH_SCORE_RADIX - 1))
}

fn add_weighted_difference(distance: &mut u64, left: u8, right: u8, weight: u64) {
    *distance = distance.saturating_add(u64::from(left.abs_diff(right)).saturating_mul(weight));
}

fn add_mismatch(distance: &mut u64, left: u8, right: u8, penalty: u64) {
    if left != right {
        *distance = distance.saturating_add(penalty);
    }
}

fn circular_frame_rule_distance(left: u8, right: u8) -> u64 {
    let period = SMB1_FRAME_RULE_CONFIG.period;
    let left = u16::from(left) % period;
    let right = u16::from(right) % period;
    u64::from(left.abs_diff(right).min(period - left.abs_diff(right)))
}

fn smb1_baseline_distance(current: Smb1FrameState, reference: Smb1FrameState) -> u64 {
    let distance = smb1_level_distance(current, reference)
        .saturating_add(smb1_motion_distance(current, reference))
        .saturating_add(smb1_camera_distance(current, reference));
    distance.min(SMB1_SEARCH_SCORE_RADIX - 1)
}

fn smb1_level_distance(current: Smb1FrameState, reference: Smb1FrameState) -> u64 {
    let mut distance = 0_u64;
    add_mismatch(
        &mut distance,
        current.world_number,
        reference.world_number,
        100_000_000,
    );
    add_mismatch(
        &mut distance,
        current.area_number,
        reference.area_number,
        100_000_000,
    );
    add_mismatch(
        &mut distance,
        current.level_number,
        reference.level_number,
        100_000_000,
    );
    add_mismatch(
        &mut distance,
        u8::from(current.in_level_engine()),
        u8::from(reference.in_level_engine()),
        50_000_000,
    );
    add_weighted_difference(
        &mut distance,
        current.operation_mode,
        reference.operation_mode,
        2_000_000,
    );
    add_weighted_difference(
        &mut distance,
        current.operation_task,
        reference.operation_task,
        2_000_000,
    );
    add_mismatch(
        &mut distance,
        current.engine_subroutine,
        reference.engine_subroutine,
        5_000_000,
    );
    add_mismatch(
        &mut distance,
        current.player_state,
        reference.player_state,
        5_000_000,
    );
    add_weighted_difference(
        &mut distance,
        current.area_type,
        reference.area_type,
        1_000_000,
    );
    distance
}

fn smb1_motion_distance(current: Smb1FrameState, reference: Smb1FrameState) -> u64 {
    let mut distance = 0_u64;
    distance = distance.saturating_add(
        u64::from(
            current
                .world_position()
                .abs_diff(reference.world_position()),
        ) * 8,
    );
    distance = distance.saturating_add(
        u64::from(
            current
                .player_y_position()
                .abs_diff(reference.player_y_position()),
        ) * 4,
    );
    add_weighted_difference(
        &mut distance,
        current.player_x_speed,
        reference.player_x_speed,
        16,
    );
    add_weighted_difference(
        &mut distance,
        current.player_y_speed,
        reference.player_y_speed,
        4,
    );
    distance = distance.saturating_add(
        u64::from((current.player_collision_bits ^ reference.player_collision_bits).count_ones())
            * 512,
    );
    if let (Some(current_fingerprint), Some(reference_fingerprint)) =
        (current.ram_fingerprint, reference.ram_fingerprint)
    {
        distance = distance.saturating_add(
            u64::from((current_fingerprint ^ reference_fingerprint).count_ones()) * 4_096,
        );
    }
    distance = distance.saturating_add(
        circular_frame_rule_distance(current.frame_rule, reference.frame_rule) * 16,
    );
    distance
}

fn smb1_camera_distance(current: Smb1FrameState, reference: Smb1FrameState) -> u64 {
    let mut distance = 0_u64;
    add_weighted_difference(
        &mut distance,
        current.screen_left_x,
        reference.screen_left_x,
        4,
    );
    add_weighted_difference(
        &mut distance,
        current.player_x_scroll,
        reference.player_x_scroll,
        4,
    );
    add_weighted_difference(
        &mut distance,
        current.flagpole_collision_y,
        reference.flagpole_collision_y,
        2,
    );
    add_weighted_difference(
        &mut distance,
        current.screen_routine_task,
        reference.screen_routine_task,
        512,
    );
    add_weighted_difference(
        &mut distance,
        current.screen_timer,
        reference.screen_timer,
        2,
    );
    add_mismatch(
        &mut distance,
        current.sprite0_hit_detect_flag,
        reference.sprite0_hit_detect_flag,
        512,
    );
    distance
}

fn ram_fingerprint(ram: &[u8]) -> u64 {
    let mut fingerprint = 14_695_981_039_346_656_037_u64;
    for &byte in ram {
        fingerprint ^= u64::from(byte);
        fingerprint = fingerprint.wrapping_mul(1_099_511_628_211_u64);
    }
    fingerprint
}

fn milestone(machine: &NesMachine, pc: u16) -> Smb1Milestone {
    Smb1Milestone {
        frame: machine.state.ppu.frame,
        cpu_cycles: machine.state.timing.cpu_cycles,
        ppu_dots: machine.state.timing.ppu_dots,
        ppu_scanline: machine.state.ppu.scanline,
        ppu_dot: machine.state.ppu.dot,
        instruction: machine.state.cpu.instructions,
        pc,
    }
}

fn provisional_flagpole_glitch_kind(
    variant: Smb1FinishVariant,
    contact_write_observed: bool,
    contact_write_value: u8,
) -> Option<Smb1FlagpoleGlitchKind> {
    match variant {
        Smb1FinishVariant::FlagpoleGlitch if contact_write_observed => {
            Some(if contact_write_value >= SMB1_FLAGPOLE_FULL_MIN_Y {
                Smb1FlagpoleGlitchKind::Full
            } else if contact_write_value >= SMB1_FLAGPOLE_PARTIAL_MIN_Y {
                Smb1FlagpoleGlitchKind::Partial
            } else {
                Smb1FlagpoleGlitchKind::Unclassified
            })
        }
        Smb1FinishVariant::FlagpoleGlitch | Smb1FinishVariant::UnclassifiedFlagpoleContact => {
            Some(Smb1FlagpoleGlitchKind::Unclassified)
        }
        _ => None,
    }
}

fn provisional_post_contact_outcome(variant: Smb1FinishVariant) -> Smb1FlagpolePostContactOutcome {
    match variant {
        Smb1FinishVariant::FlagpoleGlitch | Smb1FinishVariant::UnclassifiedFlagpoleContact => {
            Smb1FlagpolePostContactOutcome::ProofPending
        }
        _ => Smb1FlagpolePostContactOutcome::NotApplicable,
    }
}

fn glitch_kind_confirmed_without_post_contact(variant: Smb1FinishVariant) -> bool {
    !matches!(
        variant,
        Smb1FinishVariant::FlagpoleGlitch | Smb1FinishVariant::UnclassifiedFlagpoleContact
    )
}

fn post_contact_verification_complete_without_post_contact(variant: Smb1FinishVariant) -> bool {
    !matches!(
        variant,
        Smb1FinishVariant::FlagpoleGlitch | Smb1FinishVariant::UnclassifiedFlagpoleContact
    )
}

fn finish_evidence_for_step(
    machine: &NesMachine,
    previous: Smb1FrameState,
    current: Smb1FrameState,
    step: CpuStep,
) -> Option<Smb1FinishEvidence> {
    let contact_write = machine
        .last_accesses
        .iter()
        .find(|access| {
            access.kind == BusAccessKind::Write && access.address == FLAGPOLE_COLLISION_Y
        })
        .copied();
    let entered_flagpole_slide = current.in_level_engine()
        && current.engine_subroutine == 4
        && current.player_state == 3
        && previous.engine_subroutine != 4;
    let left_level_without_contact = level_exit_without_contact(previous, current);

    if contact_write.is_some() && !previous.in_level_engine() && !current.in_level_engine() {
        return None;
    }

    let (variant, contact_write) = if let Some(contact) = contact_write {
        let variant = if previous.in_level_engine()
            && previous.engine_subroutine == 8
            && previous.player_state == 0
        {
            Smb1FinishVariant::NormalFlagpole
        } else if previous.in_level_engine() || entered_flagpole_slide {
            Smb1FinishVariant::FlagpoleGlitch
        } else {
            Smb1FinishVariant::UnclassifiedFlagpoleContact
        };
        (variant, Some(contact))
    } else if entered_flagpole_slide {
        (Smb1FinishVariant::FlagpoleGlitch, None)
    } else if left_level_without_contact {
        (level_exit_variant(previous, current), None)
    } else {
        return None;
    };

    Some(Smb1FinishEvidence {
        variant,
        contact_write_observed: contact_write.is_some(),
        contact_write_pc: contact_write.map_or(0, |_| step.pc_before),
        contact_write_value: contact_write.map_or(0, |access| access.value),
        milestone: milestone(machine, step.pc_before),
        previous_engine_subroutine: previous.engine_subroutine,
        previous_player_state: previous.player_state,
        previous_player_page: previous.player_page,
        previous_player_x: previous.player_x,
        previous_player_y: previous.player_y,
        engine_subroutine: current.engine_subroutine,
        player_state: current.player_state,
        flagpole_collision_y: current.flagpole_collision_y,
        world_number: current.world_number,
        area_number: current.area_number,
        entered_flagpole_slide,
        flagpole_glitch_kind: provisional_flagpole_glitch_kind(
            variant,
            contact_write.is_some(),
            contact_write.map_or(0, |access| access.value),
        ),
        post_contact_outcome: provisional_post_contact_outcome(variant),
        flagpole_glitch_kind_confirmed: glitch_kind_confirmed_without_post_contact(variant),
        flagpole_slide_exit_y: None,
        entered_end_level_routine: false,
        rightward_walk_frames_observed: 0,
        post_contact_frames_observed: 0,
        post_contact_verification_complete: post_contact_verification_complete_without_post_contact(
            variant,
        ),
        post_contact_completion_observed: false,
        post_contact_damage_or_death_observed: false,
        course_transition_milestone: None,
        course_transition_course: None,
        frames_from_contact_to_course_transition: None,
    })
}

fn finish_evidence_for_boundary(
    previous: Smb1FrameState,
    current: Smb1FrameState,
) -> Option<Smb1FinishEvidence> {
    let observed_flag_touch = current.is_flag_touch(previous);
    let entered_flagpole_slide = current.in_level_engine()
        && current.engine_subroutine == 4
        && current.player_state == 3
        && previous.engine_subroutine != 4;
    let left_level_without_contact = level_exit_without_contact(previous, current);
    let variant = if observed_flag_touch
        && previous.in_level_engine()
        && previous.engine_subroutine == 8
        && previous.player_state == 0
    {
        Smb1FinishVariant::NormalFlagpole
    } else if entered_flagpole_slide {
        Smb1FinishVariant::FlagpoleGlitch
    } else if left_level_without_contact {
        level_exit_variant(previous, current)
    } else {
        return None;
    };
    Some(Smb1FinishEvidence {
        variant,
        contact_write_observed: false,
        contact_write_pc: 0,
        contact_write_value: 0,
        milestone: Smb1Milestone {
            frame: current.frame,
            cpu_cycles: current.cpu_cycles,
            ppu_dots: current.ppu_dots,
            ppu_scanline: current.ppu_scanline,
            ppu_dot: current.ppu_dot,
            instruction: 0,
            pc: current.program_counter,
        },
        previous_engine_subroutine: previous.engine_subroutine,
        previous_player_state: previous.player_state,
        previous_player_page: previous.player_page,
        previous_player_x: previous.player_x,
        previous_player_y: previous.player_y,
        engine_subroutine: current.engine_subroutine,
        player_state: current.player_state,
        flagpole_collision_y: current.flagpole_collision_y,
        world_number: current.world_number,
        area_number: current.area_number,
        entered_flagpole_slide,
        flagpole_glitch_kind: provisional_flagpole_glitch_kind(variant, false, 0),
        post_contact_outcome: provisional_post_contact_outcome(variant),
        flagpole_glitch_kind_confirmed: glitch_kind_confirmed_without_post_contact(variant),
        flagpole_slide_exit_y: None,
        entered_end_level_routine: false,
        rightward_walk_frames_observed: 0,
        post_contact_frames_observed: 0,
        post_contact_verification_complete: post_contact_verification_complete_without_post_contact(
            variant,
        ),
        post_contact_completion_observed: false,
        post_contact_damage_or_death_observed: false,
        course_transition_milestone: None,
        course_transition_course: None,
        frames_from_contact_to_course_transition: None,
    })
}

#[derive(Debug, Clone, Copy)]
// This is an intentionally small state machine. The booleans are orthogonal
// proof facts, and flattening them into enums would make the hot path harder to
// inspect without reducing its bounded state.
#[allow(clippy::struct_excessive_bools)]
struct Smb1PostContactVerifier {
    contact_frame: u64,
    contact_y: u8,
    last_state: Smb1FrameState,
    flagpole_slide_exit_y: Option<u8>,
    entered_end_level_routine: bool,
    rightward_walk_frames_observed: u16,
    post_contact_frames_observed: u16,
    post_contact_damage_or_death_observed: bool,
    post_contact_completion_observed: bool,
    awaiting_expected_course_handoff: bool,
    kind: Smb1FlagpoleGlitchKind,
    outcome: Smb1FlagpolePostContactOutcome,
    confirmed: bool,
    complete: bool,
}

impl Smb1PostContactVerifier {
    fn new(evidence: Smb1FinishEvidence, state: Smb1FrameState) -> Self {
        Self {
            contact_frame: evidence.milestone.frame,
            contact_y: if evidence.contact_write_observed {
                evidence.contact_write_value
            } else {
                evidence.flagpole_collision_y
            },
            last_state: state,
            flagpole_slide_exit_y: None,
            entered_end_level_routine: false,
            rightward_walk_frames_observed: 0,
            post_contact_frames_observed: 0,
            post_contact_damage_or_death_observed: false,
            post_contact_completion_observed: false,
            awaiting_expected_course_handoff: false,
            kind: evidence
                .flagpole_glitch_kind
                .unwrap_or(Smb1FlagpoleGlitchKind::Unclassified),
            outcome: evidence.post_contact_outcome,
            confirmed: false,
            complete: false,
        }
    }

    fn mark_input_ended(&mut self) {
        if !self.complete {
            self.outcome = Smb1FlagpolePostContactOutcome::InputEndedBeforeProof;
        }
    }

    fn mark_invalidated_by_terminal(&mut self) {
        if !self.complete {
            self.kind = Smb1FlagpoleGlitchKind::Unclassified;
            self.outcome = Smb1FlagpolePostContactOutcome::InvalidatedByDamageOrDeath;
            self.confirmed = false;
            self.post_contact_damage_or_death_observed = true;
            self.awaiting_expected_course_handoff = false;
            self.complete = true;
        }
    }

    fn grounded_completion_transition(previous: Smb1FrameState, current: Smb1FrameState) -> bool {
        previous.engine_subroutine == 5
            && current.engine_subroutine == 5
            && previous.operation_task >= 3
            && current.operation_task < 3
            && current.operation_mode == 1
            && current.player_state == 0
    }

    fn can_defer_expected_course_transition(&self, current: Smb1FrameState) -> bool {
        let previous = self.last_state;
        self.contact_y >= SMB1_FLAGPOLE_FULL_MIN_Y
            && self.entered_end_level_routine
            && self.rightward_walk_frames_observed == 0
            && !self.post_contact_damage_or_death_observed
            && !self.awaiting_expected_course_handoff
            && previous.has_initialized_course_identity()
            && current.has_initialized_course_identity()
            && previous.operation_mode == 1
            && current.operation_mode == 1
            && previous.operation_task == 3
            && current.operation_task == 3
            && previous.engine_subroutine == 5
            && current.engine_subroutine == 5
            && previous.player_state == 0
            && current.player_state == 0
            && previous.course_identity() != current.course_identity()
            && previous.world_position() == current.world_position()
    }

    /// Record the ROM's course-load step without treating it as proof. The
    /// next observation must be the grounded PlayerEndLevel task drop or the
    /// pending full-glitch proof fails closed.
    fn observe_expected_course_transition(&mut self, current: Smb1FrameState) {
        if self.complete || !self.can_defer_expected_course_transition(current) {
            return;
        }
        // This is an instruction-level course-load observation rather than a
        // completed frame boundary. The next boundary owns the sample count;
        // counting both would report one more post-contact frame than the
        // target-level measurement path.
        self.last_state = current;
        self.awaiting_expected_course_handoff = true;
    }

    fn observe(&mut self, current: Smb1FrameState) {
        if self.complete || current.frame <= self.contact_frame {
            return;
        }

        let previous = self.last_state;
        self.post_contact_frames_observed = self
            .post_contact_frames_observed
            .saturating_add(1)
            .min(SMB1_FLAGPOLE_POST_CONTACT_MAX_FRAMES);
        if self.awaiting_expected_course_handoff {
            let completed_expected_handoff =
                Self::grounded_completion_transition(previous, current)
                    && previous.course_identity() == current.course_identity();
            if !completed_expected_handoff {
                self.mark_invalidated_by_terminal();
                return;
            }
            self.awaiting_expected_course_handoff = false;
            self.post_contact_completion_observed = true;
        }
        if current.engine_subroutine == 5 {
            if !self.entered_end_level_routine {
                self.flagpole_slide_exit_y = Some(current.player_y);
            }
            self.entered_end_level_routine = true;
        }
        // Count movement on the handoff frame as well as between two
        // routine-5 samples. A full glitch is specifically the path that
        // never begins the rightward end-level walk; waiting for a second
        // routine-5 sample would miss a walk that starts immediately when
        // `GameEngineSubroutine` changes from the slide state. Require the
        // grounded player state on that first handoff so the
        // flagpole-to-base repositioning itself is not mistaken for the
        // end-level walk; once routine 5 is established, retain the existing
        // movement evidence even while the player-state byte settles.
        if current.engine_subroutine == 5
            && (previous.engine_subroutine == 5 || current.player_state == 0)
            && current.world_position() > previous.world_position()
        {
            self.rightward_walk_frames_observed =
                self.rightward_walk_frames_observed.saturating_add(1);
        }
        // `PlayerEndLevel` lowers `OperMode_Task` before the next course is
        // loaded. Treat that transition as completion evidence, not as the
        // generic course-change invalidation below. Grounded `Player_State=0`
        // is required so an airborne task drop cannot be promoted to full.
        let completed_level_transition = Self::grounded_completion_transition(previous, current);
        let course_changed = current.world_number != previous.world_number
            || current.area_number != previous.area_number;
        if completed_level_transition {
            self.post_contact_completion_observed = true;
        }
        if current.engine_subroutine == 11
            || current.operation_mode != 1
            || (course_changed && !completed_level_transition)
        {
            self.post_contact_damage_or_death_observed = true;
        }
        self.last_state = current;

        if self.post_contact_damage_or_death_observed {
            self.kind = Smb1FlagpoleGlitchKind::Unclassified;
            self.outcome = Smb1FlagpolePostContactOutcome::InvalidatedByDamageOrDeath;
            self.confirmed = false;
            self.complete = true;
            return;
        }

        if self.contact_y >= SMB1_FLAGPOLE_FULL_MIN_Y {
            if self.rightward_walk_frames_observed > 0 {
                self.kind = Smb1FlagpoleGlitchKind::Unclassified;
                self.outcome = Smb1FlagpolePostContactOutcome::HighContactWithWalk;
                self.confirmed = false;
                self.complete = true;
            } else if self.entered_end_level_routine && self.post_contact_completion_observed {
                self.kind = Smb1FlagpoleGlitchKind::Full;
                self.outcome = Smb1FlagpolePostContactOutcome::ConfirmedFull;
                self.confirmed = true;
                self.complete = true;
            } else if self.post_contact_frames_observed >= SMB1_FLAGPOLE_POST_CONTACT_MAX_FRAMES {
                self.kind = Smb1FlagpoleGlitchKind::Unclassified;
                self.outcome = if self.entered_end_level_routine {
                    Smb1FlagpolePostContactOutcome::HighContactNoWalkBounded
                } else {
                    Smb1FlagpolePostContactOutcome::HighContactTimeout
                };
                self.confirmed = false;
                self.complete = true;
            }
        } else if self.contact_y >= SMB1_FLAGPOLE_PARTIAL_MIN_Y {
            if self.entered_end_level_routine && self.rightward_walk_frames_observed > 0 {
                self.kind = Smb1FlagpoleGlitchKind::Partial;
                self.outcome = Smb1FlagpolePostContactOutcome::ConfirmedPartial;
                self.confirmed = true;
                self.complete = true;
            } else if self.post_contact_frames_observed >= SMB1_FLAGPOLE_POST_CONTACT_MAX_FRAMES {
                self.kind = Smb1FlagpoleGlitchKind::Unclassified;
                self.outcome = Smb1FlagpolePostContactOutcome::PartialContactTimeout;
                self.confirmed = false;
                self.complete = true;
            }
        } else if self.rightward_walk_frames_observed > 0 {
            self.kind = Smb1FlagpoleGlitchKind::Unclassified;
            self.outcome = Smb1FlagpolePostContactOutcome::LowContactWithWalk;
            self.confirmed = false;
            self.complete = true;
        } else if self.post_contact_frames_observed >= SMB1_FLAGPOLE_POST_CONTACT_MAX_FRAMES {
            self.kind = Smb1FlagpoleGlitchKind::Unclassified;
            self.outcome = Smb1FlagpolePostContactOutcome::LowContactTimeout;
            self.confirmed = false;
            self.complete = true;
        }
    }

    fn apply_to(self, evidence: &mut Smb1FinishEvidence) {
        evidence.flagpole_glitch_kind = Some(self.kind);
        evidence.post_contact_outcome = self.outcome;
        evidence.flagpole_glitch_kind_confirmed = self.confirmed;
        evidence.flagpole_slide_exit_y = self.flagpole_slide_exit_y;
        evidence.entered_end_level_routine = self.entered_end_level_routine;
        evidence.rightward_walk_frames_observed = self.rightward_walk_frames_observed;
        evidence.post_contact_frames_observed = self.post_contact_frames_observed;
        evidence.post_contact_verification_complete = self.complete;
        evidence.post_contact_damage_or_death_observed = self.post_contact_damage_or_death_observed;
        evidence.post_contact_completion_observed = self.post_contact_completion_observed;
    }
}

fn needs_post_contact_verification(variant: Smb1FinishVariant) -> bool {
    matches!(
        variant,
        Smb1FinishVariant::FlagpoleGlitch | Smb1FinishVariant::UnclassifiedFlagpoleContact
    )
}

fn level_exit_without_contact(previous: Smb1FrameState, current: Smb1FrameState) -> bool {
    // Some legacy movie formats carry an embedded startup state whose SMB1
    // course bytes are still all 0xFF. It is not a course transition, and
    // treating it as one creates a synthetic event before the first level
    // start. Preserve real exits from a known course while ignoring this
    // uninitialized-to-uninitialized boundary.
    if !previous.has_initialized_course_identity() && !current.has_initialized_course_identity() {
        return false;
    }
    let level_identity_changed = previous.world_number != current.world_number
        || previous.area_number != current.area_number;
    let death_transition =
        previous.engine_subroutine == 11 && current.engine_subroutine != previous.engine_subroutine;
    let completion_transition = (previous.engine_subroutine == 5 || previous.player_state == 3)
        && current.operation_task < 3;
    let left_game_mode = previous.in_level_engine() && current.operation_mode != 1;
    level_identity_changed || death_transition || completion_transition || left_game_mode
}

fn level_exit_variant(previous: Smb1FrameState, current: Smb1FrameState) -> Smb1FinishVariant {
    if previous.engine_subroutine == 11
        || (previous.player_state == 1
            && current.engine_subroutine == 0
            && current.player_state == 1)
    {
        Smb1FinishVariant::DeathOrRestartWithoutFlagpole
    } else if previous.engine_subroutine == 5
        || previous.player_state == 3
        || previous.world_number != current.world_number
        || previous.area_number != current.area_number
    {
        Smb1FinishVariant::NextLevelTransitionWithoutFlagpole
    } else {
        Smb1FinishVariant::UnclassifiedLevelTransitionWithoutFlagpole
    }
}

fn is_flag_touch_variant(variant: Smb1FinishVariant) -> bool {
    matches!(
        variant,
        Smb1FinishVariant::NormalFlagpole
            | Smb1FinishVariant::FlagpoleGlitch
            | Smb1FinishVariant::UnclassifiedFlagpoleContact
    )
}

fn final_victory_transition(previous: Smb1FrameState, current: Smb1FrameState) -> bool {
    current.operation_mode == VICTORY_MODE
        && previous.operation_mode != VICTORY_MODE
        && (is_final_world_level(current) || is_final_world_level(previous))
}

/// A zero-allocation pair of automatic timer events.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Smb1TimerEvents {
    /// Start event, if the level-start transition occurred on this frame.
    pub start: Option<Smb1TimerEvent>,
    /// Stop event, if the flag-touch transition occurred on this frame.
    pub stop: Option<Smb1TimerEvent>,
}

/// One machine-derived timer event suitable for JSONL or an external timer bridge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Smb1TimerEvent {
    /// Stable event schema identifier.
    pub schema: &'static str,
    /// Profile name.
    pub profile: &'static str,
    /// Event name (`level_start`, `flag_touch`, or a typed level transition).
    pub event: &'static str,
    /// Emulator frame at which the transition was observed.
    pub frame: u64,
    /// Endpoint profile that produced this event.
    pub endpoint_profile: Smb1EndpointProfile,
    /// Exact CPU/PPU milestone for the event.
    pub milestone: Smb1Milestone,
    /// Finish class, present only for a stop event.
    pub finish_variant: Option<Smb1FinishVariant>,
    /// Evidence retained for a stop event.
    pub finish_evidence: Option<Smb1FinishEvidence>,
}

impl Smb1TimerEvent {
    /// Serialize one event as a newline-terminated JSON object.
    pub fn to_json_line(self) -> Result<String, serde_json::Error> {
        let mut line = serde_json::to_string(&self)?;
        line.push('\n');
        Ok(line)
    }

    fn level_start(milestone: Smb1Milestone, endpoint_profile: Smb1EndpointProfile) -> Self {
        Self {
            schema: "nes-auto-timer",
            profile: "smb1",
            event: "level_start",
            frame: milestone.frame,
            endpoint_profile,
            milestone,
            finish_variant: None,
            finish_evidence: None,
        }
    }

    fn flag_touch(evidence: Smb1FinishEvidence) -> Self {
        let event = match evidence.variant {
            Smb1FinishVariant::DeathOrRestartWithoutFlagpole => "death_or_restart_without_flagpole",
            Smb1FinishVariant::NextLevelTransitionWithoutFlagpole => {
                "level_transition_without_flagpole"
            }
            Smb1FinishVariant::UnclassifiedLevelTransitionWithoutFlagpole => {
                "level_exit_without_flagpole"
            }
            Smb1FinishVariant::NormalFlagpole
            | Smb1FinishVariant::FlagpoleGlitch
            | Smb1FinishVariant::UnclassifiedFlagpoleContact => "flag_touch",
            Smb1FinishVariant::FinalVictory => "final_victory",
        };
        Self {
            schema: "nes-auto-timer",
            profile: "smb1",
            event,
            frame: evidence.milestone.frame,
            endpoint_profile: Smb1EndpointProfile::Flagpole,
            milestone: evidence.milestone,
            finish_variant: Some(evidence.variant),
            finish_evidence: Some(evidence),
        }
    }

    fn final_victory(milestone: Smb1Milestone) -> Self {
        Self {
            schema: "nes-auto-timer",
            profile: "smb1",
            event: "final_victory",
            frame: milestone.frame,
            endpoint_profile: Smb1EndpointProfile::FinalVictory,
            milestone,
            finish_variant: Some(Smb1FinishVariant::FinalVictory),
            finish_evidence: None,
        }
    }
}

/// State retained by a live automatic timer watcher.
#[derive(Debug, Clone, Copy)]
pub struct Smb1TimerTracker {
    previous: Smb1FrameState,
    target_level: Option<Smb1LevelIdentity>,
    endpoint_profile: Smb1EndpointProfile,
    started: bool,
    stopped: bool,
}

impl Smb1TimerTracker {
    /// Start watching from the machine's current frame boundary.
    #[must_use]
    pub fn new(machine: &NesMachine) -> Self {
        Self {
            previous: Smb1FrameState::from_machine(machine),
            target_level: None,
            endpoint_profile: Smb1EndpointProfile::Flagpole,
            started: false,
            stopped: false,
        }
    }

    /// Start watching only when the selected internal world/area begins.
    #[must_use]
    pub fn new_for_level(machine: &NesMachine, world: u8, area: u8) -> Self {
        Self {
            previous: Smb1FrameState::from_machine(machine),
            target_level: Some(Smb1LevelIdentity { world, area }),
            endpoint_profile: Smb1EndpointProfile::for_level(Some(Smb1LevelIdentity {
                world,
                area,
            })),
            started: false,
            stopped: false,
        }
    }

    fn new_started_for_level(machine: &NesMachine, target: Smb1LevelIdentity) -> Self {
        Self {
            previous: Smb1FrameState::from_machine(machine),
            target_level: Some(target),
            endpoint_profile: Smb1EndpointProfile::for_level(Some(target)),
            started: true,
            stopped: false,
        }
    }

    /// Observe one completed CPU instruction. This is the precise timer path:
    /// it can see the flagpole collision write even when the game changes
    /// `GameEngineSubroutine` later in the same frame.
    #[must_use]
    pub fn observe_step(&mut self, machine: &NesMachine, step: CpuStep) -> Smb1TimerEvents {
        let current = Smb1FrameState::from_machine(machine);
        let selected_level = match self.target_level {
            Some(target) => {
                current.world_number == target.world && current.area_number == target.area
            }
            None => true,
        };
        let start = if !self.started && selected_level && current.is_level_start(self.previous) {
            self.started = true;
            Some(Smb1TimerEvent::level_start(
                milestone(machine, step.pc_before),
                self.endpoint_profile,
            ))
        } else {
            None
        };
        let finish_event = if self.started && !self.stopped {
            match self.endpoint_profile {
                Smb1EndpointProfile::Flagpole => {
                    finish_evidence_for_step(machine, self.previous, current, step).map(
                        |evidence| {
                            self.stopped = true;
                            Smb1TimerEvent::flag_touch(evidence)
                        },
                    )
                }
                Smb1EndpointProfile::FinalVictory => {
                    final_victory_transition(self.previous, current).then(|| {
                        self.stopped = true;
                        Smb1TimerEvent::final_victory(milestone(machine, step.pc_before))
                    })
                }
            }
        } else {
            None
        };
        self.previous = current;
        Smb1TimerEvents {
            start,
            stop: finish_event,
        }
    }

    /// Observe one frame boundary and return only newly triggered events.
    ///
    /// This is a coarse fallback for consumers that only expose completed
    /// frames. A transient flagpole write can be overwritten later in the
    /// same frame, so exact automatic timing consumers must call
    /// [`Self::observe_step`] from [`nes_core::NesMachine::run_frame_with_observer`].
    #[must_use]
    pub fn observe(&mut self, machine: &NesMachine) -> Smb1TimerEvents {
        let current = Smb1FrameState::from_machine(machine);
        let selected_level = match self.target_level {
            Some(target) => {
                current.world_number == target.world && current.area_number == target.area
            }
            None => true,
        };
        let start = if !self.started && selected_level && current.is_level_start(self.previous) {
            self.started = true;
            Some(Smb1TimerEvent::level_start(
                Smb1Milestone {
                    frame: current.frame,
                    cpu_cycles: current.cpu_cycles,
                    ppu_dots: current.ppu_dots,
                    ppu_scanline: current.ppu_scanline,
                    ppu_dot: current.ppu_dot,
                    instruction: 0,
                    pc: current.program_counter,
                },
                self.endpoint_profile,
            ))
        } else {
            None
        };
        let finish_event = if self.started && !self.stopped {
            match self.endpoint_profile {
                Smb1EndpointProfile::Flagpole => {
                    finish_evidence_for_boundary(self.previous, current).map(|evidence| {
                        self.stopped = true;
                        Smb1TimerEvent::flag_touch(evidence)
                    })
                }
                Smb1EndpointProfile::FinalVictory => {
                    final_victory_transition(self.previous, current).then(|| {
                        self.stopped = true;
                        Smb1TimerEvent::final_victory(Smb1Milestone {
                            frame: current.frame,
                            cpu_cycles: current.cpu_cycles,
                            ppu_dots: current.ppu_dots,
                            ppu_scanline: current.ppu_scanline,
                            ppu_dot: current.ppu_dot,
                            instruction: 0,
                            pc: current.program_counter,
                        })
                    })
                }
            }
        } else {
            None
        };
        self.previous = current;
        Smb1TimerEvents {
            start,
            stop: finish_event,
        }
    }
}

/// Evidence-backed SMB1 level timing measurement.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Smb1TimingReport {
    /// Stable measurement schema identifier.
    pub schema: &'static str,
    /// Profile revision.
    pub profile_version: u32,
    /// Target ROM SHA-256.
    pub rom_sha256: String,
    /// Source movie/replay SHA-256.
    pub source_sha256: String,
    /// Applied-versus-embedded startup provenance for the measurement.
    pub initial_state_provenance: Smb1InitialStateProvenance,
    /// Whether this report came from a clean reset or a verified checkpoint.
    pub validation_scope: &'static str,
    /// Checkpoint provenance for segmented reports; absent for clean-reset runs.
    pub checkpoint: Option<Smb1CheckpointIdentity>,
    /// Number of input frames declared by the source.
    pub input_frames: usize,
    /// Number of frames executed before a detector event, evaluation bound, or source end.
    pub executed_frames: usize,
    /// Absolute frame bound used for checkpoint ranking, when present.
    pub evaluation_bound_frame: Option<u64>,
    /// Why execution stopped: a detector event, the optional evaluation bound,
    /// or exhaustion of the supplied input stream.
    pub termination_reason: &'static str,
    /// Replay legality policy used during measurement.
    pub legality_mode: String,
    /// Frame handoff phase used during measurement.
    pub frame_phase: FramePhaseSummary,
    /// Optional internal world/area selected for this split.
    pub target_level: Option<Smb1LevelIdentity>,
    /// Endpoint detector used by this report.
    pub endpoint_profile: Smb1EndpointProfile,
    /// Milestone selected as the timing result for non-final levels.
    pub result_boundary: Smb1ResultBoundary,
    /// Exact level-start frame boundary.
    pub level_start_frame: Option<u64>,
    /// Exact selected endpoint frame boundary: flag contact, course transition,
    /// or final victory.
    pub endpoint_frame: Option<u64>,
    /// Exact flag-touch frame boundary.
    pub flag_touch_frame: Option<u64>,
    /// `flag_touch_frame - level_start_frame`; negative is impossible for a valid run.
    pub frames_from_level_start_to_flag: Option<u64>,
    /// Raw selected-endpoint interval. Course-transition and final-victory
    /// reports use this field without applying a flag-contact frame rule.
    pub frames_from_level_start_to_endpoint: Option<u64>,
    /// Raw timing plus the rule boundary that controls effective progression.
    /// This remains separate so sub-rule gains are visible even when the
    /// displayed/effective timing is unchanged.
    pub frame_rule_timing: Option<FrameRuleTiming>,
    /// Exact level-start milestone, including sub-frame CPU/PPU position.
    pub level_start_milestone: Option<Smb1Milestone>,
    /// Exact flag-contact milestone, including sub-frame CPU/PPU position.
    pub flag_touch_milestone: Option<Smb1Milestone>,
    /// Exact endpoint milestone, including sub-frame CPU/PPU position.
    pub endpoint_milestone: Option<Smb1Milestone>,
    /// Finish class observed by the detector.
    pub finish_variant: Option<Smb1FinishVariant>,
    /// Finish evidence retained for audit and route comparison.
    pub finish_evidence: Option<Smb1FinishEvidence>,
    /// Fixed-width evidence for the post-contact star-flag exit gate.
    pub exit_phase_evidence: Option<Smb1ExitPhaseEvidence>,
    /// Fixed-size object evidence at the endpoint boundary.
    pub endpoint_object_evidence: Option<Smb1ObjectEvidence>,
    /// Bounded ROM-level fish collision/stomp transitions observed during the
    /// complete measurement or checkpoint continuation.
    pub fish_interactions: Smb1FishInteractionSummary,
    /// Cumulative CPU cycles from level start to contact.
    pub cpu_cycles_from_level_start_to_flag: Option<u64>,
    /// Cumulative PPU dots from level start to contact.
    pub ppu_dots_from_level_start_to_flag: Option<u64>,
    /// Cumulative CPU cycles from level start to the endpoint.
    pub cpu_cycles_from_level_start_to_endpoint: Option<u64>,
    /// Cumulative PPU dots from level start to the endpoint.
    pub ppu_dots_from_level_start_to_endpoint: Option<u64>,
    /// State evidence at the start transition.
    pub level_start_state: Option<Smb1FrameState>,
    /// State evidence at the flag-touch transition.
    pub flag_touch_state: Option<Smb1FrameState>,
    /// State evidence at the endpoint transition.
    pub endpoint_state: Option<Smb1FrameState>,
    /// State at the final executed frame, useful when a source does not reach the marker.
    pub final_state: Smb1FrameState,
    /// Routine selectors observed while executing the source.
    pub engine_subroutines_seen: Vec<u8>,
    /// Bounded routine transition evidence for diagnosing a desync or incomplete route.
    pub routine_transitions: Vec<Smb1RoutineTransition>,
    /// Sparse internal state samples retained for route comparison and AI consumers.
    pub sampled_states: Vec<Smb1FrameState>,
    /// Human-readable start detector contract.
    pub start_trigger: &'static str,
    /// Human-readable finish detector contract.
    pub finish_trigger: &'static str,
}

/// Comparison of two measurements made against the same cartridge image.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Smb1TimingComparison {
    /// Stable comparison schema identifier.
    pub schema: &'static str,
    /// ROM SHA-256 shared by both measurements.
    pub rom_sha256: String,
    /// Maru measurement.
    pub maru: Smb1TimingReport,
    /// HappyLee measurement.
    pub happylee: Smb1TimingReport,
    /// HappyLee frame count minus Maru frame count; positive means Maru is faster.
    pub happylee_minus_maru_frames: Option<i64>,
    /// Rule-adjusted effective frames minus Maru's rule-adjusted frames.
    /// Zero means a raw improvement stayed inside the same frame rule.
    pub happylee_minus_maru_rule_adjusted_frames: Option<i64>,
    /// Effective rule-boundary slot difference; negative means HappyLee reaches
    /// an earlier progression boundary.
    pub happylee_minus_maru_rule_slots: Option<i64>,
    /// HappyLee CPU cycles minus Maru CPU cycles.
    pub happylee_minus_maru_cpu_cycles: Option<i64>,
    /// HappyLee PPU dots minus Maru PPU dots.
    pub happylee_minus_maru_ppu_dots: Option<i64>,
    /// HappyLee source input-frame count minus Maru source input-frame count.
    pub happylee_minus_maru_input_frames: Option<i64>,
    /// Whether the two complete source movies are close enough in length for
    /// the comparison contract to be trusted.
    pub full_run_frame_count_close: bool,
    /// Independent raw timing and finish-class evidence.
    #[serde(flatten)]
    pub evidence: Smb1ComparisonEvidence,
    /// Whether both measurements found compatible, valid finish modes.
    pub comparable: bool,
    /// Explanation when the runs cannot be treated as like-for-like.
    pub comparison_warning: Option<String>,
    /// Whether both measurements found both milestones and are comparable.
    pub complete: bool,
}

struct Smb1Measurement {
    tracker: Smb1TimerTracker,
    endpoint_profile: Smb1EndpointProfile,
    result_boundary: Smb1ResultBoundary,
    level_start_state: Option<Smb1FrameState>,
    flag_touch_state: Option<Smb1FrameState>,
    endpoint_state: Option<Smb1FrameState>,
    level_start_milestone: Option<Smb1Milestone>,
    flag_touch_milestone: Option<Smb1Milestone>,
    endpoint_milestone: Option<Smb1Milestone>,
    finish_variant: Option<Smb1FinishVariant>,
    finish_evidence: Option<Smb1FinishEvidence>,
    exit_phase_evidence: Smb1ExitPhaseEvidence,
    contact_course: Option<Smb1CourseIdentity>,
    transition_invalidated: bool,
    post_contact_verifier: Option<Smb1PostContactVerifier>,
    endpoint_object_evidence: Option<Smb1ObjectEvidence>,
    fish_interactions: Smb1FishInteractionSummary,
    previous_boundary_state: Smb1FrameState,
    previous_boundary_objects: Smb1ObjectEvidence,
    executed_frames: usize,
    engine_subroutines_seen: [bool; 256],
    routine_transitions: Vec<Smb1RoutineTransition>,
    sampled_states: Vec<Smb1FrameState>,
    final_state: Smb1FrameState,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Smb1ExecutionEnd {
    FinishObserved,
    EvaluationBoundReached,
    InputExhausted,
}

impl Smb1ExecutionEnd {
    fn as_str(self) -> &'static str {
        match self {
            Self::FinishObserved => "finish_observed",
            Self::EvaluationBoundReached => "evaluation_bound_reached",
            Self::InputExhausted => "input_exhausted",
        }
    }
}

fn execution_end_for_frame(
    terminal_event_observed: bool,
    frame: u64,
    evaluation_bound_frame: Option<u64>,
) -> Option<Smb1ExecutionEnd> {
    if terminal_event_observed {
        Some(Smb1ExecutionEnd::FinishObserved)
    } else if evaluation_bound_frame.is_some_and(|bound| frame > bound) {
        Some(Smb1ExecutionEnd::EvaluationBoundReached)
    } else {
        None
    }
}

struct Smb1ReportContext<'a> {
    input_frames: usize,
    legality_mode: LegalityMode,
    rom_sha256: &'a [u8; 32],
    source_sha256: &'a [u8; 32],
    target_level: Option<Smb1LevelIdentity>,
    validation_scope: &'static str,
    checkpoint: Option<Smb1CheckpointIdentity>,
    evaluation_bound_frame: Option<u64>,
    frame_phase: FramePhaseSummary,
    initial_state_provenance: Smb1InitialStateProvenance,
}

#[derive(Debug, Clone, Copy)]
struct Smb1TimingCompatibility {
    endpoint_profile: Smb1CompatibilityCheck,
    full_run_frame_count: Smb1CompatibilityCheck,
    frame_rule_config: Smb1CompatibilityCheck,
    result_boundary: Smb1CompatibilityCheck,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Smb1CompatibilityCheck {
    Match,
    Mismatch,
}

impl From<bool> for Smb1CompatibilityCheck {
    fn from(matches: bool) -> Self {
        if matches {
            Self::Match
        } else {
            Self::Mismatch
        }
    }
}

impl Smb1Measurement {
    fn new(
        machine: &NesMachine,
        target_level: Option<Smb1LevelIdentity>,
        startup_frames: usize,
        result_boundary: Smb1ResultBoundary,
    ) -> Self {
        let tracker = target_level.map_or_else(
            || Smb1TimerTracker::new(machine),
            |target| Smb1TimerTracker::new_for_level(machine, target.world, target.area),
        );
        let endpoint_profile = Smb1EndpointProfile::for_level(target_level);
        Self {
            tracker,
            endpoint_profile,
            result_boundary,
            level_start_state: None,
            flag_touch_state: None,
            endpoint_state: None,
            level_start_milestone: None,
            flag_touch_milestone: None,
            endpoint_milestone: None,
            finish_variant: None,
            finish_evidence: None,
            exit_phase_evidence: Smb1ExitPhaseEvidence::default(),
            contact_course: None,
            transition_invalidated: false,
            post_contact_verifier: None,
            endpoint_object_evidence: None,
            fish_interactions: Smb1FishInteractionSummary::default(),
            previous_boundary_state: Smb1FrameState::from_machine(machine),
            previous_boundary_objects: Smb1ObjectEvidence::from_machine(machine),
            executed_frames: startup_frames,
            engine_subroutines_seen: [false; 256],
            routine_transitions: Vec::with_capacity(64),
            sampled_states: Vec::with_capacity(512),
            final_state: Smb1FrameState::from_machine(machine),
        }
    }

    fn new_started_for_level(
        machine: &NesMachine,
        target_level: Smb1LevelIdentity,
        level_start_milestone: Smb1Milestone,
        level_start_state: Smb1FrameState,
        result_boundary: Smb1ResultBoundary,
    ) -> Self {
        let mut measurement = Self {
            tracker: Smb1TimerTracker::new_started_for_level(machine, target_level),
            endpoint_profile: Smb1EndpointProfile::for_level(Some(target_level)),
            result_boundary,
            level_start_state: Some(level_start_state),
            flag_touch_state: None,
            endpoint_state: None,
            level_start_milestone: Some(level_start_milestone),
            flag_touch_milestone: None,
            endpoint_milestone: None,
            finish_variant: None,
            finish_evidence: None,
            exit_phase_evidence: Smb1ExitPhaseEvidence::default(),
            contact_course: None,
            transition_invalidated: false,
            post_contact_verifier: None,
            endpoint_object_evidence: None,
            fish_interactions: Smb1FishInteractionSummary::default(),
            previous_boundary_state: Smb1FrameState::from_machine(machine),
            previous_boundary_objects: Smb1ObjectEvidence::from_machine(machine),
            executed_frames: usize::try_from(machine.state.ppu.frame).unwrap_or(usize::MAX),
            engine_subroutines_seen: [false; 256],
            routine_transitions: Vec::with_capacity(64),
            sampled_states: Vec::with_capacity(512),
            final_state: Smb1FrameState::from_machine(machine),
        };
        measurement.engine_subroutines_seen
            [usize::from(measurement.final_state.engine_subroutine)] = true;
        measurement
    }

    fn record_events(
        &mut self,
        machine: &NesMachine,
        events: &Smb1TimerEvents,
        state: Smb1FrameState,
    ) -> bool {
        if let Some(event) = events.start {
            if self.level_start_milestone.is_none() {
                self.level_start_milestone = Some(event.milestone);
                self.level_start_state = Some(state);
            }
        }
        if let Some(event) = events.stop {
            if self.finish_variant.is_none() {
                self.finish_variant = event.finish_variant;
                self.finish_evidence = event.finish_evidence;
                if event.finish_variant.is_some_and(is_flag_touch_variant) {
                    self.contact_course = Some(state.course_identity());
                    self.exit_phase_evidence.contact =
                        Some(smb1_exit_phase_snapshot(machine, event.milestone));
                }
                if event
                    .finish_variant
                    .is_some_and(needs_post_contact_verification)
                {
                    if let Some(evidence) = event.finish_evidence {
                        self.post_contact_verifier =
                            Some(Smb1PostContactVerifier::new(evidence, state));
                    }
                }
            }
            if event.finish_variant.is_some_and(is_flag_touch_variant)
                && self.flag_touch_milestone.is_none()
            {
                self.flag_touch_milestone = Some(event.milestone);
                self.flag_touch_state = Some(state);
            }
            if self.result_boundary == Smb1ResultBoundary::FlagContact
                || self.endpoint_profile == Smb1EndpointProfile::FinalVictory
            {
                self.endpoint_milestone = Some(event.milestone);
                self.endpoint_state = Some(state);
                self.endpoint_object_evidence = Some(Smb1ObjectEvidence::from_machine(machine));
            }
            // Both broad flagpole-contact variants require bounded
            // post-contact observation. In particular, an unclassified
            // contact must remain alive long enough to become a high/low
            // contact walk, timeout, invalidation, or proven partial/full
            // result.
            return self.result_boundary == Smb1ResultBoundary::FlagContact
                && !event
                    .finish_variant
                    .is_some_and(needs_post_contact_verification);
        }
        false
    }

    fn observe_exit_phase(
        &mut self,
        machine: &NesMachine,
        milestone: Smb1Milestone,
        previous: Smb1FrameState,
        current: Smb1FrameState,
    ) {
        if self.flag_touch_milestone.is_none() {
            return;
        }
        let task = machine.peek_cpu(STAR_FLAG_TASK_CONTROL);
        if (1..=5).contains(&task) {
            let snapshot_slot = match task {
                1 => &mut self.exit_phase_evidence.task1,
                2 => &mut self.exit_phase_evidence.task2,
                3 => &mut self.exit_phase_evidence.task3,
                4 => &mut self.exit_phase_evidence.task4,
                5 => &mut self.exit_phase_evidence.task5,
                _ => unreachable!("task range checked above"),
            };
            if snapshot_slot.is_none() {
                *snapshot_slot = Some(smb1_exit_phase_snapshot(machine, milestone));
            }
        }
        if task >= 4 {
            let snapshot = smb1_exit_phase_snapshot(machine, milestone);
            if let Some(timer) = snapshot.enemy_interval_timer.filter(|timer| *timer <= 5) {
                let index = usize::from(5 - timer);
                if self.exit_phase_evidence.enemy_interval_timer_decrements[index].is_none() {
                    self.exit_phase_evidence.enemy_interval_timer_decrements[index] =
                        Some(snapshot);
                }
            }
        }
        if self.result_boundary != Smb1ResultBoundary::CourseTransition
            || self.endpoint_milestone.is_some()
            || self.transition_invalidated
        {
            return;
        }
        if post_contact_transition_invalidated(previous, current) {
            self.transition_invalidated = true;
            return;
        }
        let Some(source_course) = self.contact_course else {
            return;
        };
        let destination_course = current.course_identity();
        if destination_course == source_course {
            return;
        }
        if !is_expected_next_course(source_course, destination_course) {
            self.transition_invalidated = true;
            return;
        }
        let Some(contact) = self.flag_touch_milestone else {
            return;
        };
        let Some(frame_gap) = milestone.frame.checked_sub(contact.frame) else {
            self.transition_invalidated = true;
            return;
        };
        self.endpoint_milestone = Some(milestone);
        self.endpoint_state = Some(current);
        self.endpoint_object_evidence = Some(Smb1ObjectEvidence::from_machine(machine));
        self.exit_phase_evidence.course_transition =
            Some(smb1_exit_phase_snapshot(machine, milestone));
        if let Some(evidence) = &mut self.finish_evidence {
            evidence.course_transition_milestone = Some(milestone);
            evidence.course_transition_course = Some(destination_course);
            evidence.frames_from_contact_to_course_transition = Some(frame_gap);
        }
    }

    fn record_step(
        &mut self,
        machine: &NesMachine,
        step: CpuStep,
        previous_state: Smb1FrameState,
    ) -> (Smb1FrameState, bool) {
        let current_state = Smb1FrameState::from_machine(machine);
        self.engine_subroutines_seen[usize::from(current_state.engine_subroutine)] = true;
        if current_state.engine_subroutine != previous_state.engine_subroutine
            && self.routine_transitions.len() < 128
        {
            self.routine_transitions.push(Smb1RoutineTransition {
                frame: current_state.frame,
                from: previous_state.engine_subroutine,
                to: current_state.engine_subroutine,
                state: current_state,
            });
        }
        let events = self.tracker.observe_step(machine, step);
        let stop_observed = self.record_events(machine, &events, current_state);
        self.observe_exit_phase(
            machine,
            milestone(machine, step.pc_before),
            previous_state,
            current_state,
        );
        self.final_state = current_state;
        (current_state, stop_observed)
    }

    fn record_boundary(&mut self, machine: &NesMachine) -> bool {
        let boundary_state = Smb1FrameState::from_machine(machine);
        let boundary_milestone = Smb1Milestone {
            frame: boundary_state.frame,
            cpu_cycles: boundary_state.cpu_cycles,
            ppu_dots: boundary_state.ppu_dots,
            ppu_scanline: boundary_state.ppu_scanline,
            ppu_dot: boundary_state.ppu_dot,
            instruction: machine.state.cpu.instructions,
            pc: boundary_state.program_counter,
        };
        let boundary_objects = Smb1ObjectEvidence::from_machine(machine);
        let previous_boundary_state = self.previous_boundary_state;
        let fish_hit_evidence = smb1_fish_hit_evidence(
            previous_boundary_state,
            self.previous_boundary_objects,
            boundary_state,
            boundary_objects,
        );
        self.fish_interactions
            .observe(boundary_state.frame, fish_hit_evidence);
        self.previous_boundary_state = boundary_state;
        self.previous_boundary_objects = boundary_objects;
        self.final_state = boundary_state;
        if boundary_state.frame % 25 == 0 && self.sampled_states.len() < 512 {
            self.sampled_states.push(boundary_state);
        }
        if let Some(verifier) = &mut self.post_contact_verifier {
            verifier.observe(boundary_state);
            if let Some(evidence) = &mut self.finish_evidence {
                verifier.apply_to(evidence);
            }
        }
        let post_contact_complete = self
            .post_contact_verifier
            .is_some_and(|verifier| verifier.complete);
        let events = self.tracker.observe(machine);
        let event_complete = self.record_events(machine, &events, boundary_state);
        if self.exit_phase_evidence.completed_contact_frame.is_none()
            && self
                .finish_evidence
                .is_some_and(|evidence| evidence.contact_write_observed)
        {
            if let Some(contact_write) = self.flag_touch_milestone {
                self.exit_phase_evidence.completed_contact_frame = Some(smb1_post_latch_snapshot(
                    machine,
                    contact_write,
                    boundary_milestone,
                ));
            }
        }
        self.observe_exit_phase(
            machine,
            boundary_milestone,
            previous_boundary_state,
            boundary_state,
        );
        if self.result_boundary == Smb1ResultBoundary::CourseTransition
            && self.endpoint_milestone.is_some()
            && self.contact_course.is_none_or(|source| {
                !is_expected_next_course(source, boundary_state.course_identity())
            })
        {
            self.endpoint_milestone = None;
            self.endpoint_state = None;
            self.endpoint_object_evidence = None;
            self.exit_phase_evidence.course_transition = None;
            self.transition_invalidated = true;
            if let Some(evidence) = &mut self.finish_evidence {
                evidence.course_transition_milestone = None;
                evidence.course_transition_course = None;
                evidence.frames_from_contact_to_course_transition = None;
            }
        }
        let selected_boundary_complete = match self.result_boundary {
            Smb1ResultBoundary::FlagContact => post_contact_complete,
            Smb1ResultBoundary::CourseTransition => {
                self.endpoint_milestone.is_some()
                    && self
                        .finish_evidence
                        .is_some_and(|evidence| evidence.post_contact_verification_complete)
            }
        };
        event_complete || selected_boundary_complete
    }

    fn evaluation_bound_for_frame(&self, bound: Option<u64>) -> Option<u64> {
        let post_contact_proof_in_flight = self
            .post_contact_verifier
            .is_some_and(|verifier| !verifier.complete)
            && self
                .flag_touch_milestone
                .zip(bound)
                .is_some_and(|(contact, bound)| contact.frame <= bound);
        (!post_contact_proof_in_flight).then_some(bound).flatten()
    }

    fn mark_input_exhausted_before_post_contact_proof(&mut self) {
        if let Some(verifier) = &mut self.post_contact_verifier {
            verifier.mark_input_ended();
            if let Some(evidence) = &mut self.finish_evidence {
                verifier.apply_to(evidence);
            }
        }
    }
}

fn smb1_exit_phase_snapshot(
    machine: &NesMachine,
    milestone: Smb1Milestone,
) -> Smb1ExitPhaseSnapshot {
    let star_flag_slot = (0..SMB1_ENEMY_SLOT_COUNT).find_map(|slot| {
        let offset = u16::try_from(slot).ok()?;
        (machine.peek_cpu(ENEMY_FLAG.saturating_add(offset)) != 0
            && machine.peek_cpu(ENEMY_ID.saturating_add(offset)) == STAR_FLAG_OBJECT_ID)
            .then(|| u8::try_from(slot).ok())
            .flatten()
    });
    let enemy_interval_timer = star_flag_slot
        .map(|slot| machine.peek_cpu(ENEMY_INTERVAL_TIMER.saturating_add(u16::from(slot))));
    Smb1ExitPhaseSnapshot {
        milestone,
        star_flag_task_control: machine.peek_cpu(STAR_FLAG_TASK_CONTROL),
        player_collision_bits: machine.peek_cpu(PLAYER_COLLISION_BITS),
        star_flag_slot,
        enemy_interval_timer,
        interval_timer_control: machine.peek_cpu(INTERVAL_TIMER_CONTROL),
        game_timer_digits: [
            machine.peek_cpu(GAME_TIMER_DISPLAY),
            machine.peek_cpu(GAME_TIMER_DISPLAY.saturating_add(1)),
            machine.peek_cpu(GAME_TIMER_DISPLAY.saturating_add(2)),
        ],
    }
}

fn smb1_post_latch_snapshot(
    machine: &NesMachine,
    contact_write: Smb1Milestone,
    completed_frame: Smb1Milestone,
) -> Smb1PostLatchSnapshot {
    Smb1PostLatchSnapshot {
        contact_write,
        completed_frame,
        flagpole_collision_y: machine.peek_cpu(FLAGPOLE_COLLISION_Y),
        player_y: machine.peek_cpu(PLAYER_Y),
        player_y_move_force: machine.peek_cpu(PLAYER_Y_MOVE_FORCE),
        player_y_speed: machine.peek_cpu(PLAYER_Y_SPEED),
        player_collision_bits: machine.peek_cpu(PLAYER_COLLISION_BITS),
        engine_subroutine: machine.peek_cpu(GAME_ENGINE_SUBROUTINE),
        star_flag_task_control: machine.peek_cpu(STAR_FLAG_TASK_CONTROL),
    }
}

fn is_expected_next_course(source: Smb1CourseIdentity, destination: Smb1CourseIdentity) -> bool {
    source.is_initialized()
        && destination.is_initialized()
        && destination.world == source.world
        && source
            .level
            .checked_add(1)
            .is_some_and(|level| destination.level == level)
}

fn post_contact_transition_invalidated(previous: Smb1FrameState, current: Smb1FrameState) -> bool {
    current.engine_subroutine == 11
        || current.number_of_lives < previous.number_of_lives
        || current.operation_mode == GAME_OVER_MODE
        || current.is_level_start(previous)
}

struct Smb1RunTimelineCollector {
    previous: Smb1FrameState,
    events: Vec<Smb1RunEvent>,
    next_attempt: u32,
    current_attempt: u32,
    last_event_key: Option<(Smb1RunEventKind, Smb1CourseIdentity)>,
    termination: Option<Smb1RunTermination>,
    final_clear_frame: Option<u64>,
    final_endpoint: Option<Smb1CourseIdentity>,
    final_state: Smb1FrameState,
    pending_flagpole: Option<(usize, Smb1PostContactVerifier)>,
    pending_flagpole_transition: Option<Smb1PendingFlagpoleTransition>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Smb1PendingFlagpoleTransition {
    event_index: usize,
    attempt: u32,
    source_course: Smb1CourseIdentity,
    contact_milestone: Smb1Milestone,
}

impl Smb1RunTimelineCollector {
    fn new(machine: &NesMachine) -> Self {
        let state = Smb1FrameState::from_machine(machine);
        Self {
            previous: state,
            events: Vec::with_capacity(128),
            next_attempt: 1,
            current_attempt: 0,
            last_event_key: None,
            termination: None,
            final_clear_frame: None,
            final_endpoint: None,
            final_state: state,
            pending_flagpole: None,
            pending_flagpole_transition: None,
        }
    }

    fn record_event(
        &mut self,
        kind: Smb1RunEventKind,
        state: Smb1FrameState,
        event_milestone: Smb1Milestone,
        finish_evidence: Option<Smb1FinishEvidence>,
        terminal: Option<Smb1RunTermination>,
        course: Smb1CourseIdentity,
    ) -> bool {
        let event_key = (kind, course);
        if kind == Smb1RunEventKind::LevelTransitionWithoutFlagpole
            && self.last_event_key == Some(event_key)
        {
            return false;
        }
        if self.events.len() >= MAX_SMB1_RUN_EVENTS {
            self.finalize_pending_flagpole(state, false);
            self.pending_flagpole_transition = None;
            self.termination = Some(Smb1RunTermination::EventHistoryLimit);
            return true;
        }
        if kind == Smb1RunEventKind::LevelTransitionWithoutFlagpole {
            self.attach_pending_flagpole_transition(event_milestone, course);
        }
        let deferred_expected_course_transition = kind
            == Smb1RunEventKind::LevelTransitionWithoutFlagpole
            && self.observe_pending_flagpole_course_transition(state);
        let invalidates_pending_flagpole = matches!(
            kind,
            Smb1RunEventKind::DeathOrRestart | Smb1RunEventKind::GameOver
        ) || (kind
            == Smb1RunEventKind::LevelTransitionWithoutFlagpole
            && !deferred_expected_course_transition);
        let ends_pending_flagpole = invalidates_pending_flagpole
            || matches!(
                kind,
                Smb1RunEventKind::VictoryMode
                    | Smb1RunEventKind::FinalVictory
                    | Smb1RunEventKind::SourceExhaustion
            );
        if ends_pending_flagpole {
            self.finalize_pending_flagpole(state, invalidates_pending_flagpole);
        }
        if matches!(
            kind,
            Smb1RunEventKind::DeathOrRestart
                | Smb1RunEventKind::GameOver
                | Smb1RunEventKind::VictoryMode
                | Smb1RunEventKind::FinalVictory
                | Smb1RunEventKind::SourceExhaustion
        ) {
            self.pending_flagpole_transition = None;
        }
        if kind == Smb1RunEventKind::LevelStart {
            // A new attempt owns a new flag-to-course pairing. A stale
            // pending touch is intentionally discarded rather than allowed
            // to cross the retry boundary.
            self.pending_flagpole_transition = None;
        }
        self.last_event_key = Some(event_key);
        self.events.push(Smb1RunEvent {
            schema: "nes-smb1-run-event",
            kind,
            attempt: self.current_attempt,
            course,
            milestone: event_milestone,
            state,
            finish_variant: finish_evidence.map(|evidence| evidence.variant),
            finish_evidence,
            terminal: terminal.is_some(),
        });
        let event_index = self.events.len().saturating_sub(1);
        if kind == Smb1RunEventKind::FlagTouch {
            if let Some(evidence) = finish_evidence {
                self.pending_flagpole_transition = Some(Smb1PendingFlagpoleTransition {
                    event_index,
                    attempt: self.current_attempt,
                    source_course: course,
                    contact_milestone: evidence.milestone,
                });
            }
        }
        if kind == Smb1RunEventKind::FlagTouch
            && finish_evidence
                .is_some_and(|evidence| needs_post_contact_verification(evidence.variant))
        {
            if let Some(evidence) = finish_evidence {
                self.pending_flagpole =
                    Some((event_index, Smb1PostContactVerifier::new(evidence, state)));
            }
        }
        if let Some(termination) = terminal {
            self.termination = Some(termination);
            if termination == Smb1RunTermination::FinalVictory {
                self.final_clear_frame = Some(event_milestone.frame);
                self.final_endpoint = Some(course);
            }
        }
        terminal.is_some()
    }

    fn attach_pending_flagpole_transition(
        &mut self,
        transition_milestone: Smb1Milestone,
        destination_course: Smb1CourseIdentity,
    ) {
        let Some(pending) = self.pending_flagpole_transition else {
            return;
        };
        if pending.attempt != self.current_attempt {
            self.pending_flagpole_transition = None;
            return;
        }
        if !pending.source_course.is_initialized() || !destination_course.is_initialized() {
            // A transition carrying an uninitialized course byte is not a
            // trustworthy next-course load. Do not let it consume the
            // pending flag touch or manufacture a destination identity.
            self.pending_flagpole_transition = None;
            return;
        }
        if pending.source_course == destination_course {
            // A task boundary without a course change is not the outcome
            // boundary. Keep waiting for the actual next-course load.
            return;
        }
        let Some(frame_gap) = transition_milestone
            .frame
            .checked_sub(pending.contact_milestone.frame)
        else {
            // Milestones are expected to be chronological. A malformed or
            // out-of-order event must not be paired with a later transition.
            self.pending_flagpole_transition = None;
            return;
        };
        if let Some(event) = self.events.get_mut(pending.event_index) {
            if let Some(evidence) = &mut event.finish_evidence {
                evidence.course_transition_milestone = Some(transition_milestone);
                evidence.course_transition_course = Some(destination_course);
                evidence.frames_from_contact_to_course_transition = Some(frame_gap);
            }
        }
        self.pending_flagpole_transition = None;
    }

    fn observe_state(
        &mut self,
        current: Smb1FrameState,
        event_milestone: Smb1Milestone,
        finish_evidence: Option<Smb1FinishEvidence>,
    ) -> bool {
        self.final_state = current;
        let mut event_observed = false;
        if current.is_level_start(self.previous) {
            self.current_attempt = self.next_attempt;
            self.next_attempt = self.next_attempt.saturating_add(1);
            event_observed = true;
            if self.record_event(
                Smb1RunEventKind::LevelStart,
                current,
                event_milestone,
                None,
                None,
                current.course_identity(),
            ) {
                self.previous = current;
                return true;
            }
        }

        if let Some(evidence) = finish_evidence {
            let kind = match evidence.variant {
                Smb1FinishVariant::NormalFlagpole
                | Smb1FinishVariant::FlagpoleGlitch
                | Smb1FinishVariant::UnclassifiedFlagpoleContact => Smb1RunEventKind::FlagTouch,
                Smb1FinishVariant::DeathOrRestartWithoutFlagpole => {
                    Smb1RunEventKind::DeathOrRestart
                }
                Smb1FinishVariant::NextLevelTransitionWithoutFlagpole
                | Smb1FinishVariant::UnclassifiedLevelTransitionWithoutFlagpole => {
                    Smb1RunEventKind::LevelTransitionWithoutFlagpole
                }
                Smb1FinishVariant::FinalVictory => Smb1RunEventKind::FinalVictory,
            };
            event_observed = true;
            if self.record_event(
                kind,
                current,
                evidence.milestone,
                Some(evidence),
                None,
                current.course_identity(),
            ) {
                self.previous = current;
                return true;
            }
        }

        if self.termination.is_none()
            && current.operation_mode == GAME_OVER_MODE
            && self.previous.operation_mode != GAME_OVER_MODE
        {
            event_observed = true;
            if self.record_event(
                Smb1RunEventKind::GameOver,
                current,
                event_milestone,
                None,
                Some(Smb1RunTermination::GameOver),
                current.course_identity(),
            ) {
                self.previous = current;
                return true;
            }
        }

        if self.termination.is_none()
            && current.operation_mode == VICTORY_MODE
            && self.previous.operation_mode != VICTORY_MODE
        {
            let final_course = if is_final_world_level(current) {
                current.course_identity()
            } else {
                self.previous.course_identity()
            };
            let final_victory =
                is_final_world_level(current) || is_final_world_level(self.previous);
            event_observed = true;
            if self.record_event(
                if final_victory {
                    Smb1RunEventKind::FinalVictory
                } else {
                    Smb1RunEventKind::VictoryMode
                },
                current,
                event_milestone,
                None,
                final_victory.then_some(Smb1RunTermination::FinalVictory),
                final_course,
            ) {
                self.previous = current;
                return true;
            }
        }

        self.previous = current;
        event_observed
    }

    fn observe_step(
        &mut self,
        machine: &NesMachine,
        step: CpuStep,
    ) -> (Smb1FrameState, bool, bool) {
        let previous = self.previous;
        let current = Smb1FrameState::from_machine(machine);
        let evidence = finish_evidence_for_step(machine, previous, current, step);
        let event_milestone = milestone(machine, step.pc_before);
        let event_observed = self.observe_state(current, event_milestone, evidence);
        let terminal = self.termination.is_some();
        (current, event_observed, terminal)
    }

    fn observe_boundary(&mut self, machine: &NesMachine) -> (bool, bool) {
        let current = Smb1FrameState::from_machine(machine);
        let previous = self.previous;
        self.observe_pending_flagpole(current);
        let evidence = finish_evidence_for_boundary(previous, current);
        let event_milestone = Smb1Milestone {
            frame: current.frame,
            cpu_cycles: current.cpu_cycles,
            ppu_dots: current.ppu_dots,
            ppu_scanline: current.ppu_scanline,
            ppu_dot: current.ppu_dot,
            instruction: 0,
            pc: current.program_counter,
        };
        let event_observed = self.observe_state(current, event_milestone, evidence);
        let terminal = self.termination.is_some();
        (event_observed, terminal)
    }

    fn observe_pending_flagpole(&mut self, current: Smb1FrameState) {
        let Some((event_index, verifier)) = self.pending_flagpole.as_mut() else {
            return;
        };
        verifier.observe(current);
        if let Some(event) = self.events.get_mut(*event_index) {
            if let Some(evidence) = &mut event.finish_evidence {
                verifier.apply_to(evidence);
            }
        }
        if verifier.complete {
            self.pending_flagpole = None;
        }
    }

    fn observe_pending_flagpole_course_transition(&mut self, current: Smb1FrameState) -> bool {
        let Some((_, verifier)) = self.pending_flagpole.as_ref() else {
            return false;
        };
        if verifier.awaiting_expected_course_handoff {
            let was_pending = true;
            self.observe_pending_flagpole(current);
            return was_pending && self.pending_flagpole.is_none();
        }
        let Some((event_index, verifier)) = self.pending_flagpole.as_mut() else {
            return false;
        };
        if !verifier.can_defer_expected_course_transition(current) {
            return false;
        }
        verifier.observe_expected_course_transition(current);
        if let Some(event) = self.events.get_mut(*event_index) {
            if let Some(evidence) = &mut event.finish_evidence {
                verifier.apply_to(evidence);
            }
        }
        true
    }

    fn finalize_pending_flagpole(&mut self, current: Smb1FrameState, invalidated: bool) {
        let Some((event_index, mut verifier)) = self.pending_flagpole.take() else {
            return;
        };
        if invalidated {
            verifier.mark_invalidated_by_terminal();
        } else {
            verifier.observe(current);
            if !verifier.complete {
                verifier.mark_input_ended();
            }
        }
        if let Some(event) = self.events.get_mut(event_index) {
            if let Some(evidence) = &mut event.finish_evidence {
                verifier.apply_to(evidence);
            }
        }
    }

    fn finish_source_exhaustion(&mut self) {
        if self.termination.is_some() {
            return;
        }
        let state = self.final_state;
        self.finalize_pending_flagpole(state, false);
        let milestone = Smb1Milestone {
            frame: state.frame,
            cpu_cycles: state.cpu_cycles,
            ppu_dots: state.ppu_dots,
            ppu_scanline: state.ppu_scanline,
            ppu_dot: state.ppu_dot,
            instruction: 0,
            pc: state.program_counter,
        };
        let _ = self.record_event(
            Smb1RunEventKind::SourceExhaustion,
            state,
            milestone,
            None,
            Some(Smb1RunTermination::SourceExhaustion),
            state.course_identity(),
        );
    }
}

fn is_final_world_level(state: Smb1FrameState) -> bool {
    state.world_number == FINAL_WORLD_NUMBER
        && state.level_number == FINAL_LEVEL_NUMBER
        && state.area_type == FINAL_CASTLE_AREA_TYPE
}

/// Measure SMB1's first level-start-to-flag interval in a validated replay.
pub fn measure_smb1_replay(
    machine: &mut NesMachine,
    replay: &Replay,
    rom_sha256: &[u8; 32],
    source_sha256: &[u8; 32],
    instruction_limit_per_frame: u64,
) -> Result<Smb1TimingReport, HarnessError> {
    measure_smb1_replay_with_frame_driver(
        machine,
        replay,
        rom_sha256,
        source_sha256,
        instruction_limit_per_frame,
        FrameDriverConfig::default(),
    )
}

/// Measure SMB1's first level-start-to-flag interval with an explicit frame
/// handoff phase.
pub fn measure_smb1_replay_with_frame_driver(
    machine: &mut NesMachine,
    replay: &Replay,
    rom_sha256: &[u8; 32],
    source_sha256: &[u8; 32],
    instruction_limit_per_frame: u64,
    frame_driver: FrameDriverConfig,
) -> Result<Smb1TimingReport, HarnessError> {
    measure_smb1_replay_with_frame_driver_and_provenance(
        machine,
        replay,
        rom_sha256,
        source_sha256,
        instruction_limit_per_frame,
        &Smb1InitialStateProvenance::from_replay(replay),
        frame_driver,
    )
}

/// Measure the first SMB1 interval with explicit startup-state provenance.
pub fn measure_smb1_replay_with_frame_driver_and_provenance(
    machine: &mut NesMachine,
    replay: &Replay,
    rom_sha256: &[u8; 32],
    source_sha256: &[u8; 32],
    instruction_limit_per_frame: u64,
    initial_state_provenance: &Smb1InitialStateProvenance,
    frame_driver: FrameDriverConfig,
) -> Result<Smb1TimingReport, HarnessError> {
    measure_smb1_replay_internal(
        machine,
        replay,
        rom_sha256,
        source_sha256,
        instruction_limit_per_frame,
        None,
        Smb1ResultBoundary::FlagContact,
        initial_state_provenance,
        frame_driver,
    )
}

/// Measure a selected SMB1 world/area interval in a validated replay.
pub fn measure_smb1_replay_for_level(
    machine: &mut NesMachine,
    replay: &Replay,
    rom_sha256: &[u8; 32],
    source_sha256: &[u8; 32],
    instruction_limit_per_frame: u64,
    world: u8,
    area: u8,
) -> Result<Smb1TimingReport, HarnessError> {
    measure_smb1_replay_for_level_with_frame_driver(
        machine,
        replay,
        rom_sha256,
        source_sha256,
        instruction_limit_per_frame,
        Smb1LevelIdentity { world, area },
        FrameDriverConfig::default(),
    )
}

/// Measure a selected SMB1 world/area interval with an explicit frame handoff
/// phase.
pub fn measure_smb1_replay_for_level_with_frame_driver(
    machine: &mut NesMachine,
    replay: &Replay,
    rom_sha256: &[u8; 32],
    source_sha256: &[u8; 32],
    instruction_limit_per_frame: u64,
    target_level: Smb1LevelIdentity,
    frame_driver: FrameDriverConfig,
) -> Result<Smb1TimingReport, HarnessError> {
    measure_smb1_replay_for_level_with_frame_driver_and_provenance(
        machine,
        replay,
        rom_sha256,
        source_sha256,
        instruction_limit_per_frame,
        target_level,
        &Smb1InitialStateProvenance::from_replay(replay),
        frame_driver,
    )
}

/// Measure a selected SMB1 level with explicit startup-state provenance.
#[allow(clippy::too_many_arguments)]
pub fn measure_smb1_replay_for_level_with_frame_driver_and_provenance(
    machine: &mut NesMachine,
    replay: &Replay,
    rom_sha256: &[u8; 32],
    source_sha256: &[u8; 32],
    instruction_limit_per_frame: u64,
    target_level: Smb1LevelIdentity,
    initial_state_provenance: &Smb1InitialStateProvenance,
    frame_driver: FrameDriverConfig,
) -> Result<Smb1TimingReport, HarnessError> {
    measure_smb1_replay_for_level_with_result_boundary_and_provenance(
        machine,
        replay,
        rom_sha256,
        source_sha256,
        instruction_limit_per_frame,
        target_level,
        Smb1ResultBoundary::FlagContact,
        initial_state_provenance,
        frame_driver,
    )
}

/// Measure a selected SMB1 level using an explicit timing-result boundary.
#[allow(clippy::too_many_arguments)]
pub fn measure_smb1_replay_for_level_with_result_boundary_and_provenance(
    machine: &mut NesMachine,
    replay: &Replay,
    rom_sha256: &[u8; 32],
    source_sha256: &[u8; 32],
    instruction_limit_per_frame: u64,
    target_level: Smb1LevelIdentity,
    result_boundary: Smb1ResultBoundary,
    initial_state_provenance: &Smb1InitialStateProvenance,
    frame_driver: FrameDriverConfig,
) -> Result<Smb1TimingReport, HarnessError> {
    measure_smb1_replay_internal(
        machine,
        replay,
        rom_sha256,
        source_sha256,
        instruction_limit_per_frame,
        Some(target_level),
        result_boundary,
        initial_state_provenance,
        frame_driver,
    )
}

/// Measure an entire SMB1 source until verified final victory, game over, or
/// source exhaustion. Unlike the level split detector, deaths and ordinary
/// level transitions are recorded and do not stop the run.
pub fn measure_smb1_run(
    machine: &mut NesMachine,
    replay: &Replay,
    rom_sha256: &[u8; 32],
    source_sha256: &[u8; 32],
    instruction_limit_per_frame: u64,
) -> Result<Smb1RunTimeline, HarnessError> {
    measure_smb1_run_with_frame_driver(
        machine,
        replay,
        rom_sha256,
        source_sha256,
        instruction_limit_per_frame,
        FrameDriverConfig::default(),
    )
}

/// Measure an entire SMB1 source with an explicit frame handoff phase.
pub fn measure_smb1_run_with_frame_driver(
    machine: &mut NesMachine,
    replay: &Replay,
    rom_sha256: &[u8; 32],
    source_sha256: &[u8; 32],
    instruction_limit_per_frame: u64,
    frame_driver: FrameDriverConfig,
) -> Result<Smb1RunTimeline, HarnessError> {
    measure_smb1_run_with_frame_driver_and_provenance(
        machine,
        replay,
        rom_sha256,
        source_sha256,
        instruction_limit_per_frame,
        &Smb1InitialStateProvenance::from_replay(replay),
        frame_driver,
    )
}

/// Measure a complete SMB1 source with explicit startup-state provenance.
pub fn measure_smb1_run_with_frame_driver_and_provenance(
    machine: &mut NesMachine,
    replay: &Replay,
    rom_sha256: &[u8; 32],
    source_sha256: &[u8; 32],
    instruction_limit_per_frame: u64,
    initial_state_provenance: &Smb1InitialStateProvenance,
    frame_driver: FrameDriverConfig,
) -> Result<Smb1RunTimeline, HarnessError> {
    replay.validate(rom_sha256)?;
    let actual_mapper = machine.state.mapper.mapper_type().id();
    if replay.header.mapper != 0 && replay.header.mapper != actual_mapper {
        return Err(HarnessError::Replay(ReplayError::MapperMismatch {
            expected: replay.header.mapper,
            actual: actual_mapper,
        }));
    }
    let startup_frames = usize::from(replay.header.startup_frame_count);
    if startup_frames > replay.inputs.len() {
        return Err(HarnessError::Replay(ReplayError::StartupFrameCountMismatch));
    }
    machine.reset_pristine_with_ram_init(replay.header.ram_init_mode);
    machine.clock_ppu_frames(u16::try_from(startup_frames).unwrap_or(u16::MAX));
    let mut collector = Smb1RunTimelineCollector::new(machine);
    let mut executed_frames = startup_frames;
    execute_smb1_run_inputs(
        machine,
        &mut collector,
        replay.inputs.iter().skip(startup_frames).copied(),
        instruction_limit_per_frame,
        &mut executed_frames,
        frame_driver,
    )?;
    let final_outcome = collector
        .termination
        .unwrap_or(Smb1RunTermination::SourceExhaustion);
    Ok(Smb1RunTimeline {
        schema: "nes-smb1-run-timeline",
        schema_version: 6,
        profile_version: SMB1_TIMING_PROFILE_VERSION,
        rom_sha256: hex_bytes(rom_sha256),
        source_sha256: hex_bytes(source_sha256),
        source_initial_state_sha256: initial_state_provenance
            .embedded_initial_state_sha256
            .clone(),
        initial_state_provenance: initial_state_provenance.clone(),
        validation_scope: "clean-reset-full-replay",
        frame_phase: frame_driver.phase_summary(),
        input_frames: replay.inputs.len(),
        executed_frames,
        final_outcome,
        final_clear_frame: collector.final_clear_frame,
        full_run_clear: final_outcome == Smb1RunTermination::FinalVictory,
        final_endpoint: collector.final_endpoint,
        events: collector.events,
        final_state: collector.final_state,
        termination_trigger: "final-world/final-level VictoryMode entry, GameOverMode entry, bounded event history, or explicit source exhaustion",
    })
}

fn execute_smb1_run_inputs<I>(
    machine: &mut NesMachine,
    collector: &mut Smb1RunTimelineCollector,
    inputs: I,
    instruction_limit_per_frame: u64,
    executed_frames: &mut usize,
    frame_driver: FrameDriverConfig,
) -> Result<(), HarnessError>
where
    I: IntoIterator<Item = FrameInput>,
{
    for input in inputs {
        if collector.termination.is_some() {
            break;
        }
        let mut terminal = false;
        run_frame_with_phase_ram_write_observer(
            machine,
            input,
            instruction_limit_per_frame,
            frame_driver,
            |machine, step| {
                if !terminal {
                    let (_, _, observed_terminal) = collector.observe_step(machine, step);
                    terminal = observed_terminal;
                }
            },
        )?;
        *executed_frames = executed_frames.saturating_add(1);
        if terminal || collector.termination.is_some() {
            break;
        }
        let (_, terminal) = collector.observe_boundary(machine);
        if terminal {
            break;
        }
    }
    collector.finish_source_exhaustion();
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn measure_smb1_replay_internal(
    machine: &mut NesMachine,
    replay: &Replay,
    rom_sha256: &[u8; 32],
    source_sha256: &[u8; 32],
    instruction_limit_per_frame: u64,
    target_level: Option<Smb1LevelIdentity>,
    result_boundary: Smb1ResultBoundary,
    initial_state_provenance: &Smb1InitialStateProvenance,
    frame_driver: FrameDriverConfig,
) -> Result<Smb1TimingReport, HarnessError> {
    replay.validate(rom_sha256)?;
    let actual_mapper = machine.state.mapper.mapper_type().id();
    if replay.header.mapper != 0 && replay.header.mapper != actual_mapper {
        return Err(HarnessError::Replay(ReplayError::MapperMismatch {
            expected: replay.header.mapper,
            actual: actual_mapper,
        }));
    }

    let startup_frames = usize::from(replay.header.startup_frame_count);
    if startup_frames > replay.inputs.len() {
        return Err(HarnessError::Replay(ReplayError::StartupFrameCountMismatch));
    }
    machine.reset_pristine_with_ram_init(replay.header.ram_init_mode);
    machine.clock_ppu_frames(u16::try_from(startup_frames).unwrap_or(u16::MAX));
    let mut measurement =
        Smb1Measurement::new(machine, target_level, startup_frames, result_boundary);
    let execution_end = execute_smb1_inputs(
        machine,
        &mut measurement,
        replay.inputs.iter().skip(startup_frames).copied(),
        instruction_limit_per_frame,
        None,
        frame_driver,
    )?;
    Ok(finalize_smb1_measurement(
        measurement,
        execution_end,
        Smb1ReportContext {
            input_frames: replay.inputs.len(),
            legality_mode: replay.header.legality_mode,
            rom_sha256,
            source_sha256,
            target_level,
            validation_scope: "clean-reset-full-replay",
            checkpoint: None,
            evaluation_bound_frame: None,
            frame_phase: frame_driver.phase_summary(),
            initial_state_provenance: initial_state_provenance.clone(),
        },
    ))
}

fn execute_smb1_inputs<I>(
    machine: &mut NesMachine,
    measurement: &mut Smb1Measurement,
    inputs: I,
    instruction_limit_per_frame: u64,
    evaluation_bound_frame: Option<u64>,
    frame_driver: FrameDriverConfig,
) -> Result<Smb1ExecutionEnd, HarnessError>
where
    I: IntoIterator<Item = FrameInput>,
{
    for input in inputs {
        let mut previous_state = Smb1FrameState::from_machine(machine);
        let mut stop_observed = false;
        run_frame_with_phase_ram_write_observer(
            machine,
            input,
            instruction_limit_per_frame,
            frame_driver,
            |machine, step| {
                if !stop_observed {
                    let (current_state, step_stopped) =
                        measurement.record_step(machine, step, previous_state);
                    previous_state = current_state;
                    if step_stopped {
                        stop_observed = true;
                    }
                }
            },
        )?;
        measurement.executed_frames += 1;
        let boundary_terminal = measurement.record_boundary(machine);
        let terminal_event_observed = stop_observed || boundary_terminal;
        let frame_evaluation_bound = measurement.evaluation_bound_for_frame(evaluation_bound_frame);
        // The instruction-level flag write can be observed while closing the
        // frame after its reported milestone. Check the detector first and
        // allow that one-frame grace before applying the absolute bound.
        if let Some(execution_end) = execution_end_for_frame(
            terminal_event_observed,
            machine.state.ppu.frame,
            frame_evaluation_bound,
        ) {
            return Ok(execution_end);
        }
    }
    measurement.mark_input_exhausted_before_post_contact_proof();
    Ok(Smb1ExecutionEnd::InputExhausted)
}

fn finalize_smb1_measurement(
    measurement: Smb1Measurement,
    execution_end: Smb1ExecutionEnd,
    context: Smb1ReportContext<'_>,
) -> Smb1TimingReport {
    let level_start_frame = measurement.level_start_milestone.map(|value| value.frame);
    let flag_touch_frame = measurement.flag_touch_milestone.map(|value| value.frame);
    let endpoint_frame = measurement.endpoint_milestone.map(|value| value.frame);
    let frames_from_level_start_to_flag = measurement
        .level_start_milestone
        .zip(measurement.flag_touch_milestone)
        .and_then(|(start, finish)| finish.frame.checked_sub(start.frame));
    let cpu_cycles_from_level_start_to_flag = measurement
        .level_start_milestone
        .zip(measurement.flag_touch_milestone)
        .and_then(|(start, finish)| finish.cpu_cycles.checked_sub(start.cpu_cycles));
    let ppu_dots_from_level_start_to_flag = measurement
        .level_start_milestone
        .zip(measurement.flag_touch_milestone)
        .and_then(|(start, finish)| finish.ppu_dots.checked_sub(start.ppu_dots));
    let frames_from_level_start_to_endpoint = measurement
        .level_start_milestone
        .zip(measurement.endpoint_milestone)
        .and_then(|(start, finish)| finish.frame.checked_sub(start.frame));
    let cpu_cycles_from_level_start_to_endpoint = measurement
        .level_start_milestone
        .zip(measurement.endpoint_milestone)
        .and_then(|(start, finish)| finish.cpu_cycles.checked_sub(start.cpu_cycles));
    let ppu_dots_from_level_start_to_endpoint = measurement
        .level_start_milestone
        .zip(measurement.endpoint_milestone)
        .and_then(|(start, finish)| finish.ppu_dots.checked_sub(start.ppu_dots));
    let frame_rule_timing = (measurement.result_boundary == Smb1ResultBoundary::FlagContact)
        .then(|| {
            measurement
                .level_start_state
                .zip(measurement.flag_touch_state)
                .zip(frames_from_level_start_to_flag)
                .and_then(|((start, finish), raw_frames)| {
                    smb1_frame_rule_config(start).and_then(|config| {
                        config.evaluate(raw_frames, start.frame_rule, finish.frame_rule)
                    })
                })
        })
        .flatten();
    let engine_subroutines_seen = measurement
        .engine_subroutines_seen
        .iter()
        .enumerate()
        .filter_map(|(value, seen)| seen.then_some(u8::try_from(value).unwrap_or_default()))
        .collect();
    Smb1TimingReport {
        schema: "nes-smb1-timing",
        profile_version: SMB1_TIMING_PROFILE_VERSION,
        rom_sha256: hex_bytes(context.rom_sha256),
        source_sha256: hex_bytes(context.source_sha256),
        initial_state_provenance: context.initial_state_provenance,
        validation_scope: context.validation_scope,
        checkpoint: context.checkpoint,
        input_frames: context.input_frames,
        executed_frames: measurement.executed_frames,
        evaluation_bound_frame: context.evaluation_bound_frame,
        termination_reason: execution_end.as_str(),
        legality_mode: legality_name(context.legality_mode).to_string(),
        frame_phase: context.frame_phase,
        target_level: context.target_level,
        endpoint_profile: measurement.endpoint_profile,
        result_boundary: measurement.result_boundary,
        level_start_frame,
        endpoint_frame,
        flag_touch_frame,
        frames_from_level_start_to_flag,
        frames_from_level_start_to_endpoint,
        frame_rule_timing,
        level_start_milestone: measurement.level_start_milestone,
        flag_touch_milestone: measurement.flag_touch_milestone,
        endpoint_milestone: measurement.endpoint_milestone,
        finish_variant: measurement.finish_variant,
        finish_evidence: measurement.finish_evidence,
        exit_phase_evidence: measurement
            .flag_touch_milestone
            .map(|_| measurement.exit_phase_evidence),
        endpoint_object_evidence: measurement.endpoint_object_evidence,
        fish_interactions: measurement.fish_interactions,
        cpu_cycles_from_level_start_to_flag,
        ppu_dots_from_level_start_to_flag,
        cpu_cycles_from_level_start_to_endpoint,
        ppu_dots_from_level_start_to_endpoint,
        level_start_state: measurement.level_start_state,
        flag_touch_state: measurement.flag_touch_state,
        endpoint_state: measurement.endpoint_state,
        final_state: measurement.final_state,
        engine_subroutines_seen,
        routine_transitions: measurement.routine_transitions,
        sampled_states: measurement.sampled_states,
        start_trigger: "first instruction boundary entering OperMode=1, OperMode_Task=3, GameEngineSubroutine=7",
        finish_trigger: smb1_finish_trigger(
            measurement.endpoint_profile,
            measurement.result_boundary,
        ),
    }
}

fn smb1_finish_trigger(
    endpoint_profile: Smb1EndpointProfile,
    result_boundary: Smb1ResultBoundary,
) -> &'static str {
    match (endpoint_profile, result_boundary) {
        (Smb1EndpointProfile::Flagpole, Smb1ResultBoundary::FlagContact) => {
            "first in-level write to FlagpoleCollisionYPos, or a frame-boundary flagpole-slide/level-transition fallback; finish_variant records the route class"
        }
        (Smb1EndpointProfile::Flagpole, Smb1ResultBoundary::CourseTransition) => {
            "first verified same-world next-level course load after classified flag contact; contact evidence remains separate"
        }
        (Smb1EndpointProfile::FinalVictory, _) => {
            "first transition into VictoryMode from the final-world/final-level course; finish_variant=FinalVictory"
        }
    }
}

fn smb1_frame_rule_config(start: Smb1FrameState) -> Option<FrameRuleConfig> {
    let is_final_castle = start.world_number == FINAL_WORLD_NUMBER
        && start.level_number == FINAL_LEVEL_NUMBER
        && start.area_type == FINAL_CASTLE_AREA_TYPE;
    (!is_final_castle).then_some(SMB1_FRAME_RULE_CONFIG)
}

/// Continue a validated SMB1 candidate from a cloned baseline checkpoint.
///
/// `inputs` must contain the candidate's complete suffix beginning at
/// `checkpoint.frame`; `input_frames` is the candidate's complete replay
/// length. The baseline source hash must match the source used to create the
/// checkpoint. The returned report keeps absolute emulator milestones so it
/// can be compared directly with a clean-reset report, while identifying the
/// segmented validation scope explicitly.
pub fn measure_smb1_segment_from_checkpoint(
    machine: &mut NesMachine,
    inputs: &[FrameInput],
    options: &Smb1SegmentOptions,
) -> Result<Smb1TimingReport, HarnessError> {
    measure_smb1_segment_from_checkpoint_with_frame_driver(
        machine,
        inputs,
        options,
        FrameDriverConfig::default(),
    )
}

/// Continue a validated SMB1 candidate with an explicit frame handoff phase.
pub fn measure_smb1_segment_from_checkpoint_with_frame_driver(
    machine: &mut NesMachine,
    inputs: &[FrameInput],
    options: &Smb1SegmentOptions,
    frame_driver: FrameDriverConfig,
) -> Result<Smb1TimingReport, HarnessError> {
    let checkpoint_frame = usize::try_from(options.checkpoint.frame).map_err(|_| {
        HarnessError::Smb1Checkpoint(
            "checkpoint frame does not fit the host index type".to_string(),
        )
    })?;
    let expected_rom_sha256 = hex_bytes(&options.rom_sha256);
    if options.checkpoint.rom_sha256 != expected_rom_sha256 {
        return Err(HarnessError::Smb1Checkpoint(
            "checkpoint ROM hash does not match the requested candidate".to_string(),
        ));
    }
    if options.checkpoint.baseline_source_sha256 != hex_bytes(&options.baseline_source_sha256) {
        return Err(HarnessError::Smb1Checkpoint(
            "checkpoint baseline source hash does not match the requested baseline".to_string(),
        ));
    }
    let expected_legality = legality_name(options.legality_mode);
    if options.checkpoint.legality_mode != expected_legality {
        return Err(HarnessError::Smb1Checkpoint(
            "checkpoint legality mode does not match the requested candidate".to_string(),
        ));
    }
    if options.checkpoint.target_level != options.target_level {
        return Err(HarnessError::Smb1Checkpoint(
            "checkpoint target level does not match the requested candidate".to_string(),
        ));
    }
    if machine.state.ppu.frame != options.checkpoint.frame {
        return Err(HarnessError::Smb1Checkpoint(format!(
            "checkpoint frame mismatch: expected {} got {}",
            options.checkpoint.frame, machine.state.ppu.frame
        )));
    }
    if state_fingerprint(machine) != options.checkpoint.state_fingerprint {
        return Err(HarnessError::Smb1Checkpoint(
            "checkpoint state fingerprint mismatch".to_string(),
        ));
    }
    if options.input_frames < checkpoint_frame
        || inputs.len() != options.input_frames.saturating_sub(checkpoint_frame)
    {
        return Err(HarnessError::Smb1Checkpoint(format!(
            "candidate suffix length mismatch: checkpoint={} input_frames={} suffix={}",
            checkpoint_frame,
            options.input_frames,
            inputs.len()
        )));
    }
    if options.level_start_milestone.frame > options.checkpoint.frame
        || options.level_start_state.frame != options.level_start_milestone.frame
        || options.level_start_state.world_number != options.target_level.world
        || options.level_start_state.area_number != options.target_level.area
    {
        return Err(HarnessError::Smb1Checkpoint(
            "level-start milestone is not valid for this checkpoint".to_string(),
        ));
    }
    let checkpoint_state = Smb1FrameState::from_machine(machine);
    if checkpoint_state.world_number != options.target_level.world
        || checkpoint_state.area_number != options.target_level.area
    {
        return Err(HarnessError::Smb1Checkpoint(
            "checkpoint is not inside the selected SMB1 level".to_string(),
        ));
    }
    validate_inputs(inputs, options.legality_mode)?;
    let mut measurement = Smb1Measurement::new_started_for_level(
        machine,
        options.target_level,
        options.level_start_milestone,
        options.level_start_state,
        options.result_boundary,
    );
    let execution_end = execute_smb1_inputs(
        machine,
        &mut measurement,
        inputs.iter().copied(),
        options.instruction_limit_per_frame,
        options.evaluation_bound_frame,
        frame_driver,
    )?;
    Ok(finalize_smb1_measurement(
        measurement,
        execution_end,
        Smb1ReportContext {
            input_frames: options.input_frames,
            legality_mode: options.legality_mode,
            rom_sha256: &options.rom_sha256,
            source_sha256: &options.source_sha256,
            target_level: Some(options.target_level),
            validation_scope: "checkpoint-segment",
            checkpoint: Some(options.checkpoint.clone()),
            evaluation_bound_frame: options.evaluation_bound_frame,
            frame_phase: frame_driver.phase_summary(),
            initial_state_provenance: Smb1InitialStateProvenance::checkpoint(
                options.checkpoint.state_fingerprint,
            ),
        },
    ))
}

/// Compare Maru and HappyLee measurements after requiring one ROM identity.
pub fn compare_smb1_timings(
    maru: Smb1TimingReport,
    happylee: Smb1TimingReport,
) -> Result<Smb1TimingComparison, String> {
    if maru.rom_sha256 != happylee.rom_sha256 {
        return Err("cannot compare SMB1 timings from different ROM hashes".to_string());
    }
    let endpoint_profile_match = maru.endpoint_profile == happylee.endpoint_profile;
    let result_boundary_match = maru.result_boundary == happylee.result_boundary;
    let happylee_minus_maru_frames = happylee
        .frames_from_level_start_to_endpoint
        .zip(maru.frames_from_level_start_to_endpoint)
        .and_then(|(happy, maru)| signed_delta(happy, maru));
    let (
        frame_rule_config_match,
        happylee_minus_maru_rule_adjusted_frames,
        happylee_minus_maru_rule_slots,
    ) = compare_frame_rule_timing(&maru, &happylee);
    let happylee_minus_maru_cpu_cycles = happylee
        .cpu_cycles_from_level_start_to_endpoint
        .zip(maru.cpu_cycles_from_level_start_to_endpoint)
        .and_then(|(happy, maru)| signed_delta(happy, maru));
    let happylee_minus_maru_ppu_dots = happylee
        .ppu_dots_from_level_start_to_endpoint
        .zip(maru.ppu_dots_from_level_start_to_endpoint)
        .and_then(|(happy, maru)| signed_delta(happy, maru));
    let happylee_minus_maru_input_frames = signed_delta(
        u64::try_from(happylee.input_frames).unwrap_or(u64::MAX),
        u64::try_from(maru.input_frames).unwrap_or(u64::MAX),
    );
    let full_run_frame_count_close = happylee_minus_maru_input_frames
        .is_some_and(|delta| delta.unsigned_abs() <= MAX_COMPARISON_INPUT_FRAME_DELTA as u64);
    let mut warnings = Vec::<String>::new();
    let compatibility = Smb1TimingCompatibility {
        endpoint_profile: endpoint_profile_match.into(),
        full_run_frame_count: full_run_frame_count_close.into(),
        frame_rule_config: frame_rule_config_match.into(),
        result_boundary: result_boundary_match.into(),
    };
    append_smb1_timing_warnings(
        &mut warnings,
        &maru,
        &happylee,
        compatibility,
        happylee_minus_maru_input_frames,
    );
    let finish_variant_match =
        compare_finish_variants(maru.finish_variant, happylee.finish_variant, &mut warnings);
    let (flagpole_glitch_kind_match, flagpole_glitch_kind_classified) =
        compare_flagpole_glitch_kinds(&maru, &happylee, &mut warnings);
    let finish_variant_compatible = finish_variant_match
        || (result_boundary_match
            && maru.result_boundary == Smb1ResultBoundary::CourseTransition
            && valid_transition_source(&maru)
            && valid_transition_source(&happylee));
    let frame_phase_match = maru.frame_phase == happylee.frame_phase;
    if !frame_phase_match {
        warnings.push("frame handoff phases differ".to_string());
    }
    let timing_profile_version_match = maru.profile_version == happylee.profile_version;
    let timing_complete = maru.frames_from_level_start_to_endpoint.is_some()
        && happylee.frames_from_level_start_to_endpoint.is_some();
    let comparable = finish_variant_compatible
        && endpoint_profile_match
        && result_boundary_match
        && full_run_frame_count_close
        && frame_rule_config_match
        && frame_phase_match
        && timing_profile_version_match
        && maru.target_level == happylee.target_level
        && maru.legality_mode == happylee.legality_mode;
    let comparison_warning = (!warnings.is_empty()).then(|| warnings.join("; "));
    Ok(Smb1TimingComparison {
        schema: "nes-smb1-timing-comparison",
        rom_sha256: maru.rom_sha256.clone(),
        complete: comparable && timing_complete,
        maru,
        happylee,
        happylee_minus_maru_frames,
        happylee_minus_maru_rule_adjusted_frames,
        happylee_minus_maru_rule_slots,
        happylee_minus_maru_cpu_cycles,
        happylee_minus_maru_ppu_dots,
        happylee_minus_maru_input_frames,
        full_run_frame_count_close,
        evidence: Smb1ComparisonEvidence {
            timing_complete,
            finish_variant_match,
            flagpole_glitch_kind_match,
            flagpole_glitch_kind_classified,
            frame_rule_config_match,
            frame_phase_match,
            timing_profile_version_match,
        },
        comparable,
        comparison_warning,
    })
}

fn valid_transition_source(report: &Smb1TimingReport) -> bool {
    match report.finish_variant {
        Some(Smb1FinishVariant::NormalFlagpole) => true,
        Some(
            Smb1FinishVariant::FlagpoleGlitch | Smb1FinishVariant::UnclassifiedFlagpoleContact,
        ) => report
            .finish_evidence
            .is_some_and(|evidence| evidence.post_contact_verification_complete),
        _ => false,
    }
}

fn finish_flagpole_glitch_kind(report: &Smb1TimingReport) -> Option<Smb1FlagpoleGlitchKind> {
    report
        .finish_evidence
        .and_then(|evidence| evidence.flagpole_glitch_kind)
}

fn finish_flagpole_glitch_kind_is_classified(report: &Smb1TimingReport) -> bool {
    match report.finish_variant {
        Some(Smb1FinishVariant::NormalFlagpole | Smb1FinishVariant::FinalVictory) => true,
        Some(Smb1FinishVariant::FlagpoleGlitch) => report.finish_evidence.is_some_and(|evidence| {
            evidence.post_contact_verification_complete
                && evidence.flagpole_glitch_kind_confirmed
                && evidence
                    .flagpole_glitch_kind
                    .is_some_and(Smb1FlagpoleGlitchKind::is_classified)
        }),
        _ => false,
    }
}

fn compare_flagpole_glitch_kinds(
    maru: &Smb1TimingReport,
    happylee: &Smb1TimingReport,
    warnings: &mut Vec<String>,
) -> (bool, bool) {
    let maru_kind = finish_flagpole_glitch_kind(maru);
    let happylee_kind = finish_flagpole_glitch_kind(happylee);
    let kind_match = match (maru.finish_variant, happylee.finish_variant) {
        (Some(Smb1FinishVariant::FlagpoleGlitch), Some(Smb1FinishVariant::FlagpoleGlitch)) => {
            maru_kind.is_some() && maru_kind == happylee_kind
        }
        (Some(Smb1FinishVariant::NormalFlagpole), Some(Smb1FinishVariant::NormalFlagpole))
        | (Some(Smb1FinishVariant::FinalVictory), Some(Smb1FinishVariant::FinalVictory)) => true,
        _ => false,
    };
    let classified = finish_flagpole_glitch_kind_is_classified(maru)
        && finish_flagpole_glitch_kind_is_classified(happylee);
    if maru.finish_variant == Some(Smb1FinishVariant::FlagpoleGlitch)
        && happylee.finish_variant == Some(Smb1FinishVariant::FlagpoleGlitch)
    {
        if !classified {
            warnings.push(
                "one or both flagpole glitches lack complete partial/full post-contact proof"
                    .to_string(),
            );
        } else if !kind_match {
            warnings.push(format!(
                "flagpole glitch kinds differ: maru={} happylee={}",
                maru_kind.map_or("unavailable", Smb1FlagpoleGlitchKind::as_str),
                happylee_kind.map_or("unavailable", Smb1FlagpoleGlitchKind::as_str)
            ));
        }
    }
    (kind_match, classified)
}

fn append_smb1_timing_warnings(
    warnings: &mut Vec<String>,
    maru: &Smb1TimingReport,
    happylee: &Smb1TimingReport,
    compatibility: Smb1TimingCompatibility,
    input_frame_delta: Option<i64>,
) {
    if compatibility.full_run_frame_count == Smb1CompatibilityCheck::Mismatch {
        warnings.push(format!(
            "complete source movie lengths differ too much: maru={} happylee={} delta={}",
            maru.input_frames,
            happylee.input_frames,
            input_frame_delta.map_or_else(|| "unavailable".to_string(), |delta| delta.to_string())
        ));
    }
    if maru.target_level != happylee.target_level {
        warnings.push(format!(
            "target level selectors differ: maru={} happylee={}",
            target_level_name(maru.target_level),
            target_level_name(happylee.target_level)
        ));
    }
    if maru.legality_mode != happylee.legality_mode {
        warnings.push(format!(
            "input legality modes differ: maru={} happylee={}",
            maru.legality_mode, happylee.legality_mode
        ));
    }
    if compatibility.endpoint_profile == Smb1CompatibilityCheck::Mismatch {
        warnings.push(format!(
            "endpoint profiles differ: maru={} happylee={}",
            maru.endpoint_profile.as_str(),
            happylee.endpoint_profile.as_str()
        ));
    }
    if compatibility.result_boundary == Smb1CompatibilityCheck::Mismatch {
        warnings.push(format!(
            "result boundaries differ: maru={} happylee={}",
            maru.result_boundary.as_str(),
            happylee.result_boundary.as_str()
        ));
    }
    if maru.frames_from_level_start_to_endpoint.is_none()
        || happylee.frames_from_level_start_to_endpoint.is_none()
    {
        warnings.push("one or both runs lack a level-start-to-endpoint interval".to_string());
    }
    if compatibility.frame_rule_config == Smb1CompatibilityCheck::Mismatch {
        warnings.push("frame-rule configurations differ or are unavailable".to_string());
    }
    if maru.profile_version != happylee.profile_version {
        warnings.push(format!(
            "timing profile revisions differ: maru={} happylee={}",
            maru.profile_version, happylee.profile_version
        ));
    }
}

fn compare_frame_rule_timing(
    maru: &Smb1TimingReport,
    happylee: &Smb1TimingReport,
) -> (bool, Option<i64>, Option<i64>) {
    let config_match = match (happylee.frame_rule_timing, maru.frame_rule_timing) {
        (Some(happylee_timing), Some(maru_timing)) => happylee_timing.config == maru_timing.config,
        (None, None) => true,
        _ => false,
    };
    let effective_delta = config_match
        .then(|| {
            happylee
                .frame_rule_timing
                .zip(maru.frame_rule_timing)
                .and_then(|(happy, maru)| {
                    signed_delta(happy.effective_frames, maru.effective_frames)
                })
        })
        .flatten();
    let rule_slot_delta = config_match
        .then(|| {
            happylee
                .frame_rule_timing
                .zip(maru.frame_rule_timing)
                .and_then(|(happy, maru)| {
                    signed_delta(happy.effective_rule_index, maru.effective_rule_index)
                })
        })
        .flatten();
    (config_match, effective_delta, rule_slot_delta)
}

fn compare_finish_variants(
    maru: Option<Smb1FinishVariant>,
    happylee: Option<Smb1FinishVariant>,
    warnings: &mut Vec<String>,
) -> bool {
    match (maru, happylee) {
        (Some(maru_variant), Some(happylee_variant))
            if maru_variant.is_comparable()
                && happylee_variant.is_comparable()
                && maru_variant == happylee_variant =>
        {
            true
        }
        (Some(maru_variant), Some(happylee_variant)) => {
            warnings.push(format!(
                "finish variants differ or are not comparable: maru={} happylee={}",
                finish_variant_name(maru_variant),
                finish_variant_name(happylee_variant)
            ));
            false
        }
        _ => {
            warnings.push("one or both runs lack a classified, valid finish variant".to_string());
            false
        }
    }
}

/// Compare two complete SMB1 run timelines with a fail-closed endpoint gate.
#[allow(clippy::too_many_lines)]
pub fn compare_smb1_runs(
    maru: Smb1RunTimeline,
    happylee: Smb1RunTimeline,
) -> Result<Smb1RunComparison, String> {
    if maru.rom_sha256 != happylee.rom_sha256 {
        return Err("cannot compare SMB1 runs from different ROM hashes".to_string());
    }
    let happylee_minus_maru_clear_frames = happylee
        .final_clear_frame
        .zip(maru.final_clear_frame)
        .and_then(|(happy, maru)| signed_delta(happy, maru));
    let happylee_minus_maru_input_frames = signed_delta(
        u64::try_from(happylee.input_frames).unwrap_or(u64::MAX),
        u64::try_from(maru.input_frames).unwrap_or(u64::MAX),
    );
    let full_run_frame_count_close = happylee_minus_maru_input_frames
        .is_some_and(|delta| delta.unsigned_abs() <= MAX_COMPARISON_INPUT_FRAME_DELTA as u64);
    let happylee_minus_maru_executed_frames = signed_delta(
        u64::try_from(happylee.executed_frames).unwrap_or(u64::MAX),
        u64::try_from(maru.executed_frames).unwrap_or(u64::MAX),
    );
    let executed_frame_count_close = happylee_minus_maru_executed_frames
        .is_some_and(|delta| delta.unsigned_abs() <= MAX_COMPARISON_INPUT_FRAME_DELTA as u64);
    let applied_initial_state_match = maru.initial_state_provenance.applied_initial_state
        == happylee.initial_state_provenance.applied_initial_state;
    let embedded_initial_state_match = maru.initial_state_provenance.embedded_initial_state_sha256
        == happylee
            .initial_state_provenance
            .embedded_initial_state_sha256;
    let initial_state_provenance_match = applied_initial_state_match;
    let final_endpoint_match = maru.full_run_clear
        && happylee.full_run_clear
        && maru.final_endpoint.is_some()
        && maru.final_endpoint == happylee.final_endpoint;
    let frame_phase_match = maru.frame_phase == happylee.frame_phase;
    let full_run_clear = maru.full_run_clear && happylee.full_run_clear;
    let profile_version_match = maru.profile_version == happylee.profile_version;
    let mut warnings = Vec::new();
    if !full_run_frame_count_close {
        warnings.push(format!(
            "complete source movie lengths differ too much: maru={} happylee={} delta={}",
            maru.input_frames,
            happylee.input_frames,
            happylee_minus_maru_input_frames
                .map_or_else(|| "unavailable".to_string(), |delta| delta.to_string())
        ));
    }
    if !executed_frame_count_close {
        warnings.push(format!(
            "emulator executed frame counts diverge too much: maru={} happylee={} delta={}",
            maru.executed_frames,
            happylee.executed_frames,
            happylee_minus_maru_executed_frames
                .map_or_else(|| "unavailable".to_string(), |delta| delta.to_string())
        ));
    }
    if !applied_initial_state_match {
        warnings.push(format!(
            "applied initial-state provenance differs: maru={:?} happylee={:?}",
            maru.initial_state_provenance.applied_initial_state,
            happylee.initial_state_provenance.applied_initial_state,
        ));
    }
    if !maru.full_run_clear || !happylee.full_run_clear {
        warnings.push(format!(
            "one or both runs lack verified final victory: maru={} happylee={}",
            format_run_termination(maru.final_outcome),
            format_run_termination(happylee.final_outcome)
        ));
    }
    if !final_endpoint_match {
        warnings.push(format!(
            "final endpoint mismatch or unavailable: maru={} happylee={}",
            course_identity_name(maru.final_endpoint),
            course_identity_name(happylee.final_endpoint)
        ));
    }
    if !frame_phase_match {
        warnings.push("frame handoff phases differ".to_string());
    }
    if !profile_version_match {
        warnings.push(format!(
            "timing profile revisions differ: maru={} happylee={}",
            maru.profile_version, happylee.profile_version
        ));
    }
    let comparable = full_run_clear
        && full_run_frame_count_close
        && initial_state_provenance_match
        && executed_frame_count_close
        && frame_phase_match
        && profile_version_match
        && final_endpoint_match;
    let comparison_warning = (!warnings.is_empty()).then(|| warnings.join("; "));
    Ok(Smb1RunComparison {
        schema: "nes-smb1-run-comparison",
        schema_version: 8,
        rom_sha256: maru.rom_sha256.clone(),
        maru,
        happylee,
        happylee_minus_maru_clear_frames,
        happylee_minus_maru_input_frames,
        happylee_minus_maru_executed_frames,
        gates: Smb1RunComparisonGates {
            full_run_frame_count_close: full_run_frame_count_close.into(),
            applied_initial_state_match: applied_initial_state_match.into(),
            embedded_initial_state_match: embedded_initial_state_match.into(),
            initial_state_provenance_match: initial_state_provenance_match.into(),
            executed_frame_count_close: executed_frame_count_close.into(),
            final_endpoint_match: final_endpoint_match.into(),
            frame_phase_match: frame_phase_match.into(),
            profile_version_match: profile_version_match.into(),
            full_run_clear: full_run_clear.into(),
            comparable: comparable.into(),
            complete: comparable.into(),
        },
        comparison_warning,
    })
}

fn signed_delta(happylee: u64, maru: u64) -> Option<i64> {
    i64::try_from(happylee)
        .ok()?
        .checked_sub(i64::try_from(maru).ok()?)
}

fn finish_variant_name(variant: Smb1FinishVariant) -> &'static str {
    match variant {
        Smb1FinishVariant::NormalFlagpole => "normal_flagpole",
        Smb1FinishVariant::FlagpoleGlitch => "flagpole_glitch",
        Smb1FinishVariant::UnclassifiedFlagpoleContact => "unclassified_flagpole_contact",
        Smb1FinishVariant::DeathOrRestartWithoutFlagpole => "death_or_restart_without_flagpole",
        Smb1FinishVariant::NextLevelTransitionWithoutFlagpole => {
            "next_level_transition_without_flagpole"
        }
        Smb1FinishVariant::UnclassifiedLevelTransitionWithoutFlagpole => {
            "unclassified_level_transition_without_flagpole"
        }
        Smb1FinishVariant::FinalVictory => "final_victory",
    }
}

fn target_level_name(level: Option<Smb1LevelIdentity>) -> String {
    level.map_or_else(
        || "first".to_string(),
        |value| format!("{}:{}", value.world, value.area),
    )
}

fn format_run_termination(termination: Smb1RunTermination) -> &'static str {
    match termination {
        Smb1RunTermination::FinalVictory => "final_victory",
        Smb1RunTermination::GameOver => "game_over",
        Smb1RunTermination::SourceExhaustion => "source_exhaustion",
        Smb1RunTermination::EventHistoryLimit => "event_history_limit",
    }
}

fn course_identity_name(course: Option<Smb1CourseIdentity>) -> String {
    course.map_or_else(
        || "unavailable".to_string(),
        |value| {
            format!(
                "{}-{} area {} type {}",
                value.world, value.level, value.area, value.area_type
            )
        },
    )
}

fn legality_name(mode: LegalityMode) -> &'static str {
    match mode {
        LegalityMode::StrictNoContradictoryDirections => "strict-no-contradictory-directions",
        LegalityMode::Permissive => "permissive",
    }
}

fn hex_bytes(bytes: &[u8]) -> String {
    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(output, "{byte:02x}");
    }
    output
}

fn nonzero_hash(hash: &[u8; 32]) -> Option<[u8; 32]> {
    hash.iter().any(|byte| *byte != 0).then_some(*hash)
}

fn state_fingerprint(machine: &NesMachine) -> u64 {
    let mut hasher = DefaultHasher::new();
    machine.state.hash(&mut hasher);
    machine.frame_buffer.frame.hash(&mut hasher);
    machine.frame_buffer.pixels.hash(&mut hasher);
    for access in &machine.last_accesses {
        access.address.hash(&mut hasher);
        access.value.hash(&mut hasher);
        (access.kind == BusAccessKind::Write).hash(&mut hasher);
    }
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use super::{
        finish_evidence_for_boundary, measure_smb1_segment_from_checkpoint,
        smb1_checkpoint_identity, FrameDriverConfig, FramePhaseSummary, Smb1ExecutionEnd,
        Smb1FinishEvidence, Smb1FinishVariant, Smb1FishInteractionSummary, Smb1FlagpoleGlitchKind,
        Smb1FlagpolePostContactOutcome, Smb1FrameState, Smb1LevelIdentity, Smb1Milestone,
        Smb1ObjectEvidence, Smb1PostContactVerifier, Smb1RunEventKind, Smb1RunTermination,
        Smb1RunTimeline, Smb1RunTimelineCollector, Smb1SearchObjective, Smb1TimingReport,
        Smb1WaypointProfile, SMB1_FLAGPOLE_FULL_MIN_Y, SMB1_FLAGPOLE_PARTIAL_MIN_Y,
        SMB1_FLAGPOLE_POST_CONTACT_MAX_FRAMES, SMB1_FRAME_RULE_CONFIG, SMB1_TIMING_PROFILE_VERSION,
    };
    use nes_core::{ControllerButton, LegalityMode, NesMachine};

    fn test_machine() -> NesMachine {
        let mut rom = vec![0; 16 + 32 * 1024 + 8 * 1024];
        rom[0..4].copy_from_slice(b"NES\x1A");
        rom[4] = 2;
        rom[5] = 1;
        rom[6] = 1;
        NesMachine::new(nes_cartridge::Cartridge::from_bytes(&rom).expect("test ROM parses"))
            .expect("test machine constructs")
    }

    fn test_timing_report(
        target_level: Option<Smb1LevelIdentity>,
        legality_mode: &str,
        frame_phase: FramePhaseSummary,
    ) -> Smb1TimingReport {
        Smb1TimingReport {
            schema: "nes-smb1-timing",
            profile_version: SMB1_TIMING_PROFILE_VERSION,
            rom_sha256: "rom".to_string(),
            source_sha256: "source".to_string(),
            initial_state_provenance: super::Smb1InitialStateProvenance::clean_reset(None),
            validation_scope: "clean-reset-full-replay",
            checkpoint: None,
            input_frames: 1,
            executed_frames: 1,
            evaluation_bound_frame: None,
            termination_reason: "finish_observed",
            legality_mode: legality_mode.to_string(),
            frame_phase,
            target_level,
            endpoint_profile: super::Smb1EndpointProfile::Flagpole,
            result_boundary: super::Smb1ResultBoundary::FlagContact,
            level_start_frame: Some(1),
            endpoint_frame: Some(2),
            flag_touch_frame: Some(2),
            frames_from_level_start_to_flag: Some(1),
            frames_from_level_start_to_endpoint: Some(1),
            frame_rule_timing: None,
            level_start_milestone: None,
            flag_touch_milestone: None,
            endpoint_milestone: None,
            finish_variant: Some(Smb1FinishVariant::NormalFlagpole),
            finish_evidence: None,
            exit_phase_evidence: None,
            endpoint_object_evidence: None,
            fish_interactions: Smb1FishInteractionSummary::default(),
            cpu_cycles_from_level_start_to_flag: Some(3),
            ppu_dots_from_level_start_to_flag: Some(9),
            cpu_cycles_from_level_start_to_endpoint: Some(3),
            ppu_dots_from_level_start_to_endpoint: Some(9),
            level_start_state: None,
            flag_touch_state: None,
            endpoint_state: None,
            final_state: Smb1FrameState::default(),
            engine_subroutines_seen: Vec::new(),
            routine_transitions: Vec::new(),
            sampled_states: Vec::new(),
            start_trigger: "start",
            finish_trigger: "finish",
        }
    }

    #[test]
    fn search_action_palette_is_deterministic_and_legal() {
        let first = super::smb1_search_candidates();
        let second = super::smb1_search_candidates();
        assert_eq!(first, second);
        assert_eq!(first.len(), super::SMB1_SEARCH_PALETTE_SIZE);
        assert_eq!(first.len(), 36);
        for input in &first {
            assert!(LegalityMode::PHYSICAL_CONTROLLER.is_valid(input.port1));
            assert_eq!(input.port2, 0);
            assert_eq!(
                input.port1 & (ControllerButton::SELECT | ControllerButton::START),
                0
            );
        }
        let actual = first
            .iter()
            .copied()
            .collect::<std::collections::HashSet<_>>();
        assert_eq!(actual.len(), first.len());
        for horizontal in [0, ControllerButton::LEFT, ControllerButton::RIGHT] {
            for vertical in [0, ControllerButton::UP, ControllerButton::DOWN] {
                for action in [
                    0,
                    ControllerButton::A,
                    ControllerButton::B,
                    ControllerButton::A | ControllerButton::B,
                ] {
                    assert!(actual.contains(&nes_core::FrameInput::new(
                        horizontal | vertical | action,
                        0,
                    )));
                }
            }
        }
        assert!(first.iter().any(|input| {
            input.port1 & (ControllerButton::RIGHT | ControllerButton::DOWN)
                == (ControllerButton::RIGHT | ControllerButton::DOWN)
        }));
        assert!(first.iter().any(|input| {
            input.port1 & (ControllerButton::LEFT | ControllerButton::UP)
                == (ControllerButton::LEFT | ControllerButton::UP)
        }));
        assert!(!first.iter().any(|input| {
            input.port1 & (ControllerButton::LEFT | ControllerButton::RIGHT)
                == (ControllerButton::LEFT | ControllerButton::RIGHT)
        }));
        assert!(!first.iter().any(|input| {
            input.port1 & (ControllerButton::UP | ControllerButton::DOWN)
                == (ControllerButton::UP | ControllerButton::DOWN)
        }));
    }

    #[test]
    fn baseline_distance_is_zero_for_the_same_internal_state() {
        let machine = test_machine();
        let objective = Smb1SearchObjective::new(Smb1LevelIdentity { world: 0, area: 0 });
        let primary_only = objective.progress(&machine);
        assert_eq!(primary_only.baseline_distance, None);
        assert_eq!(primary_only.score, primary_only.primary_score);
        let state = Smb1FrameState::from_machine_with_ram_fingerprint(&machine);
        let progress = objective.progress_with_reference(&machine, Some(&state));
        assert_eq!(progress.baseline_distance, Some(0));
        assert_eq!(
            progress.score,
            progress.primary_score * super::SMB1_SEARCH_SCORE_RADIX
        );
        let json = serde_json::to_string(&progress).expect("progress serializes");
        assert!(json.contains("baseline_distance"));
        assert!(json.contains("primary_score"));
    }

    #[test]
    fn baseline_distance_tracks_meaningful_internal_state_changes() {
        let reference = Smb1FrameState {
            operation_mode: 1,
            operation_task: 3,
            engine_subroutine: 8,
            player_state: 1,
            player_page: 2,
            player_x: 80,
            player_y: 96,
            player_x_speed: 32,
            frame_rule: 5,
            ..Default::default()
        };
        let mut current = reference;
        current.player_page = current.player_page.saturating_add(1);
        current.player_y_speed = 24;
        current.player_collision_bits = 0x04;
        current.engine_subroutine = 11;
        let distance = super::smb1_baseline_distance(current, reference);
        assert!(distance > 0);
    }

    #[test]
    fn ram_fingerprint_captures_non_pixel_emulator_state() {
        let reference_machine = test_machine();
        let mut changed_machine = reference_machine.clone();
        changed_machine.state.ram[0] ^= 1;
        let reference = Smb1FrameState::from_machine_with_ram_fingerprint(&reference_machine);
        let changed = Smb1FrameState::from_machine_with_ram_fingerprint(&changed_machine);
        assert_ne!(changed.ram_fingerprint, reference.ram_fingerprint);
        assert!(super::smb1_baseline_distance(changed, reference) > 0);
    }

    #[test]
    fn frame_rule_distance_wraps_the_twenty_one_frame_cycle() {
        assert_eq!(super::circular_frame_rule_distance(0, 20), 1);
        assert_eq!(super::circular_frame_rule_distance(5, 15), 10);
    }

    #[test]
    fn primary_score_always_dominates_the_baseline_tie_break() {
        assert!(
            super::compose_smb1_search_score(41, super::SMB1_SEARCH_SCORE_RADIX - 1)
                < super::compose_smb1_search_score(42, 0)
        );
        assert_eq!(
            super::compose_smb1_search_score(u64::MAX, u64::MAX),
            u64::MAX
        );
    }

    #[test]
    fn route_waypoint_gradient_stays_inside_score_radix_headroom() {
        let maximum_route_distance = u64::from(u8::MAX)
            * (super::SMB1_WAYPOINT_WORLD_DISTANCE_WEIGHT
                + super::SMB1_WAYPOINT_AREA_DISTANCE_WEIGHT
                + super::SMB1_WAYPOINT_POINTER_DISTANCE_WEIGHT);
        let maximum_position_score = u64::from(u16::MAX) * 1024;
        assert!(
            maximum_route_distance < maximum_position_score,
            "route nudge must stay below the full position-score range"
        );
        let maximum_primary_score = 1_000_000_000
            + 100_000_000
            + 50_000_000
            + 100_000_000
            + maximum_route_distance
            + u64::from(u16::MAX) * 1024
            + u64::from(u8::MAX) * 4
            + u64::from(20_u8);
        let maximum_composed_score = maximum_primary_score
            .checked_mul(super::SMB1_SEARCH_SCORE_RADIX)
            .and_then(|score| score.checked_add(super::SMB1_SEARCH_SCORE_RADIX - 1));
        assert!(
            maximum_composed_score.is_some(),
            "waypoint score must not saturate the baseline-distance composition"
        );
    }

    #[test]
    fn detects_level_start_transition() {
        let previous = Smb1FrameState {
            frame: 10,
            operation_mode: 1,
            operation_task: 2,
            engine_subroutine: 0,
            player_state: 0,
            player_page: 0,
            player_x: 0,
            player_y: 0,
            player_y_high: 0,
            player_x_speed: 0,
            player_y_speed: 0,
            player_collision_bits: 0,
            area_type: 0,
            screen_left_x: 0,
            player_x_scroll: 0,
            flagpole_collision_y: 0,
            screen_routine_task: 0,
            screen_timer: 0,
            sprite0_hit_detect_flag: 0,
            ppu_status: 0,
            ..Default::default()
        };
        let current = Smb1FrameState {
            frame: 11,
            operation_mode: 1,
            operation_task: 3,
            engine_subroutine: 7,
            ..previous
        };
        assert!(current.is_level_start(previous));
    }

    #[test]
    fn final_level_uses_final_victory_endpoint_and_transition() {
        let target = Smb1LevelIdentity {
            world: super::FINAL_WORLD_NUMBER,
            area: 3,
        };
        assert_eq!(
            super::Smb1EndpointProfile::for_level(Some(target)),
            super::Smb1EndpointProfile::FinalVictory
        );
        assert_eq!(
            super::Smb1EndpointProfile::for_level(Some(Smb1LevelIdentity { world: 0, area: 3 })),
            super::Smb1EndpointProfile::Flagpole
        );

        let previous = Smb1FrameState {
            operation_mode: 1,
            operation_task: 3,
            world_number: super::FINAL_WORLD_NUMBER,
            level_number: super::FINAL_LEVEL_NUMBER,
            area_number: 3,
            area_type: super::FINAL_CASTLE_AREA_TYPE,
            ..Default::default()
        };
        let current = Smb1FrameState {
            operation_mode: super::VICTORY_MODE,
            ..previous
        };
        assert!(super::final_victory_transition(previous, current));
        assert!(!super::final_victory_transition(current, current));
    }

    #[test]
    fn object_evidence_reads_all_rom_slots_and_flying_fish_motion() {
        let mut machine = test_machine();
        let slot = 5_usize;
        machine.state.ram[super::ENEMY_FLAG as usize + slot] = 1;
        machine.state.ram[super::ENEMY_ID as usize + slot] = super::FLYING_CHEEP_CHEEP_ID;
        machine.state.ram[super::ENEMY_STATE as usize + slot] = super::ENEMY_DEFEATED_STATE_BIT;
        machine.state.ram[super::ENEMY_COLLISION_BITS as usize + slot] =
            super::ENEMY_COLLISION_CONTACT_BIT;
        machine.state.ram[super::ENEMY_PAGE as usize + slot] = 2;
        machine.state.ram[super::ENEMY_X as usize + slot] = 0x88;
        machine.state.ram[super::ENEMY_Y_HIGH as usize + slot] = 1;
        machine.state.ram[super::ENEMY_Y as usize + slot] = 0x40;
        machine.state.ram[super::ENEMY_X_SPEED as usize + slot] = 0x18;
        machine.state.ram[super::ENEMY_Y_SPEED as usize + slot] = 0x80;
        machine.state.ram[super::ENEMY_REL_X as usize + slot] = 0x31;
        machine.state.ram[super::ENEMY_REL_Y as usize + slot] = 0x52;

        let evidence = super::Smb1ObjectEvidence::from_machine(&machine);
        let captured = evidence.enemy_slots[slot];
        assert_eq!(evidence.active_enemy_mask, 1 << slot);
        assert_eq!(evidence.flying_cheep_cheep_mask, 1 << slot);
        assert_eq!(evidence.flying_cheep_cheep_negative_y_speed_mask, 1 << slot);
        assert_eq!(evidence.flying_cheep_cheep_collision_mask, 1 << slot);
        assert_eq!(evidence.flying_cheep_cheep_defeated_mask, 1 << slot);
        assert_eq!(captured.slot, 5);
        assert!(captured.active);
        assert_eq!(captured.id, super::FLYING_CHEEP_CHEEP_ID);
        assert_eq!(captured.state, super::ENEMY_DEFEATED_STATE_BIT);
        assert_eq!(captured.collision_bits, super::ENEMY_COLLISION_CONTACT_BIT);
        assert_eq!(captured.page, 2);
        assert_eq!(captured.x, 0x88);
        assert_eq!(captured.y_high, 1);
        assert_eq!(captured.y, 0x40);
        assert_eq!(captured.x_speed, 0x18);
        assert_eq!(captured.y_speed, 0x80);
        assert_eq!(captured.relative_x, 0x31);
        assert_eq!(captured.relative_y, 0x52);

        let state = Smb1FrameState {
            operation_mode: 1,
            operation_task: 3,
            world_number: super::FINAL_WORLD_NUMBER,
            area_number: 3,
            ..Default::default()
        };
        let waypoint = Smb1WaypointProfile::flying_cheep_cheep(Smb1LevelIdentity {
            world: super::FINAL_WORLD_NUMBER,
            area: 3,
        });
        assert!(waypoint.matches(state, evidence));
        assert!(
            super::smb1_hotspot_signature_from_evidence(state, evidence)
                .flying_cheep_cheep_negative_y_speed_mask
                .count_ones()
                > 0
        );
        assert!(!waypoint.matches(
            Smb1FrameState {
                area_number: 2,
                ..state
            },
            evidence
        ));
        let progress = Smb1SearchObjective::with_waypoint(
            Smb1LevelIdentity {
                world: super::FINAL_WORLD_NUMBER,
                area: 3,
            },
            waypoint,
        )
        .progress_from_state_and_objects(state, evidence, 0, None);
        assert!(progress.waypoint_matched);
        assert!(progress.primary_score > 0);
    }

    #[test]
    fn ram_area_pointer_waypoint_requires_course_and_raw_pointer() {
        let mut machine = test_machine();
        machine.state.ram[super::OPER_MODE as usize] = 1;
        machine.state.ram[super::OPER_MODE_TASK as usize] = 3;
        machine.state.ram[super::WORLD_NUMBER as usize] = 35;
        machine.state.ram[super::AREA_NUMBER as usize] = 2;
        machine.state.ram[super::AREA_POINTER as usize] = 0x3c;

        let state = Smb1FrameState::from_machine(&machine);
        let waypoint =
            Smb1WaypointProfile::ram_area_pointer(Smb1LevelIdentity { world: 35, area: 2 }, 0x3c);
        assert!(!waypoint.matches(state, Smb1ObjectEvidence::default()));
        assert!(waypoint.matches_with_area_pointer(
            state,
            Smb1ObjectEvidence::default(),
            Some(0x3c)
        ));
        assert!(!waypoint.matches_with_area_pointer(
            state,
            Smb1ObjectEvidence::default(),
            Some(0x1f)
        ));
        assert!(waypoint.matches_instruction_state(state, 0x3c));
        assert!(!waypoint.matches_instruction_state(state, 0x1f));

        let progress =
            Smb1SearchObjective::with_waypoint(Smb1LevelIdentity { world: 35, area: 2 }, waypoint)
                .progress(&machine);
        assert_eq!(progress.area_pointer, 0x3c);
        assert!(progress.waypoint_matched);
        assert_eq!(progress.primary_score, 0);
        assert_eq!(progress.score, 0);
    }

    #[test]
    fn post_latch_waypoint_matches_only_a_completed_boundary_state() {
        let target_level = Smb1LevelIdentity { world: 3, area: 0 };
        let waypoint = Smb1WaypointProfile::flagpole_post_latch(target_level, 0xa4, 0xa5);
        let base = Smb1FrameState {
            operation_mode: 1,
            operation_task: 3,
            world_number: 3,
            area_number: 0,
            engine_subroutine: 5,
            flagpole_collision_y: 0xa4,
            player_y: 0xa4,
            ..Default::default()
        };

        assert!(!waypoint.matches(base, Smb1ObjectEvidence::default()));
        assert!(waypoint.matches(
            Smb1FrameState {
                player_y: 0xa5,
                ..base
            },
            Smb1ObjectEvidence::default()
        ));
        assert!(waypoint.matches(
            Smb1FrameState {
                star_flag_task_control: 2,
                ..base
            },
            Smb1ObjectEvidence::default()
        ));
        assert!(!waypoint.matches_instruction_state(
            Smb1FrameState {
                player_y: 0xa5,
                ..base
            },
            0
        ));
        assert!(!waypoint.matches(
            Smb1FrameState {
                engine_subroutine: 2,
                player_y: 0xa5,
                ..base
            },
            Smb1ObjectEvidence::default()
        ));
        assert!(!waypoint.matches(
            Smb1FrameState {
                flagpole_collision_y: 0xa5,
                player_y: 0xa5,
                ..base
            },
            Smb1ObjectEvidence::default()
        ));
    }

    #[test]
    fn flagpole_gate_waypoint_requires_a_real_contact_and_bit_zero_clear() {
        let target_level = Smb1LevelIdentity { world: 3, area: 0 };
        let waypoint = Smb1WaypointProfile::flagpole_gate_open(target_level);
        let base = Smb1FrameState {
            operation_mode: 1,
            operation_task: 3,
            world_number: 3,
            area_number: 0,
            engine_subroutine: 5,
            flagpole_collision_y: 0xa4,
            player_collision_bits: 0xff,
            ..Default::default()
        };

        assert!(!waypoint.matches(base, Smb1ObjectEvidence::default()));
        assert!(!waypoint.matches(
            Smb1FrameState {
                player_collision_bits: 0xfd,
                ..base
            },
            Smb1ObjectEvidence::default()
        ));
        let matched = Smb1FrameState {
            player_collision_bits: 0xfe,
            ..base
        };
        assert!(waypoint.matches(matched, Smb1ObjectEvidence::default()));
        assert!(!waypoint.matches(
            Smb1FrameState {
                flagpole_collision_y: 0,
                ..matched
            },
            Smb1ObjectEvidence::default()
        ));
        assert!(!waypoint.matches(
            Smb1FrameState {
                engine_subroutine: 4,
                ..matched
            },
            Smb1ObjectEvidence::default()
        ));
        assert!(!waypoint.matches_instruction_state(matched, 0));

        let progress = Smb1SearchObjective::with_waypoint(target_level, waypoint)
            .progress_from_state_and_objects(matched, Smb1ObjectEvidence::default(), 0, None);
        assert!(progress.waypoint_matched);
        assert_eq!(progress.primary_score, 0);
        assert_eq!(progress.score, 0);
    }

    #[test]
    fn fish_hit_evidence_requires_a_rising_rom_collision_latch() {
        let previous_state = Smb1FrameState {
            player_y_speed: 0x10,
            ..Default::default()
        };
        let current_state = Smb1FrameState {
            player_y_speed: super::PLAYER_STOMP_BOUNCE_SPEED,
            ..previous_state
        };
        let previous_objects = super::Smb1ObjectEvidence {
            flying_cheep_cheep_mask: 1,
            ..Default::default()
        };
        let current_objects = super::Smb1ObjectEvidence {
            flying_cheep_cheep_mask: 1,
            flying_cheep_cheep_collision_mask: 1,
            flying_cheep_cheep_defeated_mask: 1,
            ..previous_objects
        };
        let evidence = super::smb1_fish_hit_evidence(
            previous_state,
            previous_objects,
            current_state,
            current_objects,
        );
        assert_eq!(evidence.collision_bit_rising_mask, 1);
        assert_eq!(evidence.defeated_state_rising_mask, 1);
        assert_eq!(evidence.stomp_mask, 1);
        assert!(evidence.collision_observed());
        assert!(evidence.stomp_observed());
        assert!(evidence.stomp_bounce_observed);

        let unchanged = super::smb1_fish_hit_evidence(
            current_state,
            current_objects,
            current_state,
            current_objects,
        );
        assert_eq!(unchanged, super::Smb1FishHitEvidence::default());
    }

    #[test]
    fn fish_interaction_summary_bounds_events_without_losing_counts() {
        let mut summary = super::Smb1FishInteractionSummary::default();
        summary.observe(
            42,
            super::Smb1FishHitEvidence {
                collision_bit_rising_mask: 1,
                defeated_state_rising_mask: 1,
                stomp_mask: 1,
                stomp_bounce_observed: true,
                ..Default::default()
            },
        );
        summary.observe(
            43,
            super::Smb1FishHitEvidence {
                collision_bit_rising_mask: 2,
                collision_without_stomp_mask: 2,
                ..Default::default()
            },
        );
        for frame in 100..(100 + super::MAX_SMB1_FISH_INTERACTION_EVENTS as u64) {
            summary.observe(
                frame,
                super::Smb1FishHitEvidence {
                    collision_bit_rising_mask: 4,
                    ..Default::default()
                },
            );
        }

        assert_eq!(
            summary.collision_event_count,
            u32::try_from(super::MAX_SMB1_FISH_INTERACTION_EVENTS)
                .expect("test event cap fits u32")
                + 2
        );
        assert_eq!(summary.defeated_state_event_count, 1);
        assert_eq!(summary.stomp_event_count, 1);
        assert_eq!(summary.collision_without_stomp_event_count, 1);
        assert_eq!(summary.collision_slot_mask, 0b111);
        assert_eq!(summary.defeated_slot_mask, 1);
        assert_eq!(summary.stomp_slot_mask, 1);
        assert_eq!(
            summary.events.len(),
            super::MAX_SMB1_FISH_INTERACTION_EVENTS
        );
        assert!(summary.events_truncated);
        assert_eq!(summary.events[0].frame, 42);
        assert_eq!(summary.events[1].frame, 43);
        assert!(summary.events[0].stomp_bounce_observed);
    }

    #[test]
    fn detects_flag_touch_transition() {
        let previous = Smb1FrameState {
            frame: 20,
            operation_mode: 1,
            operation_task: 3,
            engine_subroutine: 8,
            player_state: 1,
            player_page: 3,
            player_x: 200,
            player_y: 80,
            player_y_high: 0,
            player_x_speed: 0,
            player_y_speed: 0,
            player_collision_bits: 0,
            area_type: 0,
            screen_left_x: 0,
            player_x_scroll: 0,
            flagpole_collision_y: 0,
            screen_routine_task: 0,
            screen_timer: 0,
            sprite0_hit_detect_flag: 0,
            ppu_status: 0,
            ..Default::default()
        };
        let current = Smb1FrameState {
            frame: 21,
            engine_subroutine: 4,
            player_state: 3,
            flagpole_collision_y: 72,
            ..previous
        };
        assert!(current.is_flag_touch(previous));
    }

    #[test]
    fn classifies_normal_flagpole_contact() {
        let previous = Smb1FrameState {
            frame: 20,
            operation_mode: 1,
            operation_task: 3,
            engine_subroutine: 8,
            player_state: 0,
            flagpole_collision_y: 0,
            ..Default::default()
        };
        let current = Smb1FrameState {
            frame: 21,
            engine_subroutine: 4,
            player_state: 3,
            flagpole_collision_y: 0x50,
            ..previous
        };
        let evidence = finish_evidence_for_boundary(previous, current).expect("finish evidence");
        assert_eq!(evidence.variant, Smb1FinishVariant::NormalFlagpole);
        assert!(!evidence.contact_write_observed);
        assert!(evidence.entered_flagpole_slide);
    }

    #[test]
    fn classifies_flagpole_slide_without_contact_as_glitch() {
        let previous = Smb1FrameState {
            frame: 20,
            operation_mode: 1,
            operation_task: 3,
            engine_subroutine: 8,
            player_state: 0,
            flagpole_collision_y: 0x50,
            ..Default::default()
        };
        let current = Smb1FrameState {
            frame: 21,
            engine_subroutine: 4,
            player_state: 3,
            ..previous
        };
        let evidence = finish_evidence_for_boundary(previous, current).expect("finish evidence");
        assert_eq!(evidence.variant, Smb1FinishVariant::FlagpoleGlitch);
        assert!(!evidence.contact_write_observed);
        assert!(evidence.entered_flagpole_slide);
    }

    fn glitch_contact_evidence(contact_y: u8) -> (Smb1FinishEvidence, Smb1FrameState) {
        let previous = Smb1FrameState {
            frame: 10,
            operation_mode: 1,
            operation_task: 3,
            engine_subroutine: 8,
            player_state: 1,
            world_number: 0,
            area_number: 0,
            flagpole_collision_y: 0,
            ..Default::default()
        };
        let current = Smb1FrameState {
            frame: 11,
            engine_subroutine: 4,
            player_state: 3,
            flagpole_collision_y: contact_y,
            ..previous
        };
        (
            finish_evidence_for_boundary(previous, current).expect("glitch evidence"),
            current,
        )
    }

    #[test]
    fn post_contact_verifier_distinguishes_partial_walk() {
        let (mut evidence, contact) = glitch_contact_evidence(SMB1_FLAGPOLE_PARTIAL_MIN_Y);
        let mut verifier = Smb1PostContactVerifier::new(evidence, contact);
        verifier.observe(Smb1FrameState {
            frame: 12,
            engine_subroutine: 5,
            player_state: 3,
            player_x: contact.player_x,
            ..contact
        });
        verifier.observe(Smb1FrameState {
            frame: 13,
            engine_subroutine: 5,
            player_state: 3,
            player_x: contact.player_x.wrapping_add(1),
            ..contact
        });
        verifier.observe(Smb1FrameState {
            frame: 14,
            engine_subroutine: 5,
            operation_task: 2,
            player_state: 3,
            player_x: contact.player_x.wrapping_add(1),
            ..contact
        });
        verifier.apply_to(&mut evidence);

        assert_eq!(
            evidence.flagpole_glitch_kind,
            Some(Smb1FlagpoleGlitchKind::Partial)
        );
        assert!(evidence.flagpole_glitch_kind_confirmed);
        assert!(evidence.entered_end_level_routine);
        assert_eq!(evidence.rightward_walk_frames_observed, 1);
        assert_eq!(evidence.post_contact_frames_observed, 2);
        assert_eq!(
            evidence.post_contact_outcome,
            Smb1FlagpolePostContactOutcome::ConfirmedPartial
        );
        assert!(evidence.post_contact_verification_complete);
    }

    #[test]
    fn post_contact_verifier_rejects_partial_timeout_without_walk() {
        let (mut evidence, contact) = glitch_contact_evidence(SMB1_FLAGPOLE_PARTIAL_MIN_Y);
        let mut verifier = Smb1PostContactVerifier::new(evidence, contact);
        let last_frame = contact.frame + u64::from(SMB1_FLAGPOLE_POST_CONTACT_MAX_FRAMES);
        for frame in (contact.frame + 1)..=last_frame {
            verifier.observe(Smb1FrameState {
                frame,
                engine_subroutine: 5,
                player_state: 0,
                player_x: contact.player_x,
                ..contact
            });
        }
        verifier.apply_to(&mut evidence);

        assert_eq!(
            evidence.flagpole_glitch_kind,
            Some(Smb1FlagpoleGlitchKind::Unclassified)
        );
        assert!(!evidence.flagpole_glitch_kind_confirmed);
        assert_eq!(evidence.rightward_walk_frames_observed, 0);
        assert_eq!(
            evidence.post_contact_outcome,
            Smb1FlagpolePostContactOutcome::PartialContactTimeout
        );
        assert!(evidence.post_contact_verification_complete);
    }

    #[test]
    fn post_contact_verifier_does_not_count_slide_handoff_as_walk() {
        let (mut evidence, contact) = glitch_contact_evidence(SMB1_FLAGPOLE_FULL_MIN_Y);
        let mut verifier = Smb1PostContactVerifier::new(evidence, contact);
        verifier.observe(Smb1FrameState {
            frame: 12,
            engine_subroutine: 5,
            player_state: 3,
            player_x: contact.player_x.wrapping_add(1),
            ..contact
        });
        verifier.apply_to(&mut evidence);

        assert_eq!(
            evidence.flagpole_glitch_kind,
            Some(Smb1FlagpoleGlitchKind::Unclassified)
        );
        assert!(!evidence.flagpole_glitch_kind_confirmed);
        assert_eq!(evidence.rightward_walk_frames_observed, 0);
        assert_eq!(
            evidence.post_contact_outcome,
            Smb1FlagpolePostContactOutcome::ProofPending
        );
        assert!(!evidence.post_contact_verification_complete);
    }

    #[test]
    fn post_contact_verifier_confirms_partial_on_first_walk() {
        let (mut evidence, contact) = glitch_contact_evidence(SMB1_FLAGPOLE_PARTIAL_MIN_Y);
        let mut verifier = Smb1PostContactVerifier::new(evidence, contact);
        verifier.observe(Smb1FrameState {
            frame: 12,
            engine_subroutine: 5,
            player_state: 3,
            player_x: contact.player_x,
            ..contact
        });
        verifier.observe(Smb1FrameState {
            frame: 13,
            engine_subroutine: 5,
            player_state: 3,
            player_x: contact.player_x.wrapping_add(1),
            ..contact
        });
        assert!(verifier.complete);
        verifier.apply_to(&mut evidence);

        assert_eq!(
            evidence.flagpole_glitch_kind,
            Some(Smb1FlagpoleGlitchKind::Partial)
        );
        assert!(evidence.flagpole_glitch_kind_confirmed);
        assert_eq!(
            evidence.post_contact_outcome,
            Smb1FlagpolePostContactOutcome::ConfirmedPartial
        );
        assert!(!evidence.post_contact_damage_or_death_observed);
        assert!(evidence.post_contact_verification_complete);
    }

    #[test]
    fn post_contact_verifier_distinguishes_full_no_walk_handoff() {
        let (mut evidence, contact) = glitch_contact_evidence(SMB1_FLAGPOLE_FULL_MIN_Y);
        let mut verifier = Smb1PostContactVerifier::new(evidence, contact);
        verifier.observe(Smb1FrameState {
            frame: 12,
            engine_subroutine: 5,
            player_state: 3,
            player_x: contact.player_x,
            ..contact
        });
        let last_frame = contact.frame + u64::from(SMB1_FLAGPOLE_POST_CONTACT_MAX_FRAMES);
        for frame in 13..last_frame {
            verifier.observe(Smb1FrameState {
                frame,
                engine_subroutine: 5,
                player_state: if frame >= 19 { 0 } else { 2 },
                ..contact
            });
        }
        verifier.observe(Smb1FrameState {
            frame: last_frame,
            engine_subroutine: 5,
            operation_task: 2,
            player_state: 0,
            player_x: contact.player_x,
            ..contact
        });
        verifier.apply_to(&mut evidence);

        assert_eq!(
            evidence.flagpole_glitch_kind,
            Some(Smb1FlagpoleGlitchKind::Full)
        );
        assert!(evidence.flagpole_glitch_kind_confirmed);
        assert_eq!(evidence.rightward_walk_frames_observed, 0);
        assert_eq!(
            evidence.post_contact_outcome,
            Smb1FlagpolePostContactOutcome::ConfirmedFull
        );
        assert!(evidence.post_contact_completion_observed);
        assert!(evidence.post_contact_verification_complete);
    }

    #[test]
    fn post_contact_verifier_requires_grounded_completion_handoff() {
        let (mut evidence, contact) = glitch_contact_evidence(SMB1_FLAGPOLE_FULL_MIN_Y);
        let mut verifier = Smb1PostContactVerifier::new(evidence, contact);
        verifier.observe(Smb1FrameState {
            frame: 12,
            engine_subroutine: 5,
            operation_task: 2,
            player_state: 2,
            player_x: contact.player_x,
            ..contact
        });
        let last_frame = contact.frame + u64::from(SMB1_FLAGPOLE_POST_CONTACT_MAX_FRAMES);
        for frame in 13..=last_frame {
            verifier.observe(Smb1FrameState {
                frame,
                engine_subroutine: 5,
                operation_task: 2,
                player_state: 0,
                player_x: contact.player_x,
                ..contact
            });
        }
        verifier.apply_to(&mut evidence);

        assert_eq!(
            evidence.flagpole_glitch_kind,
            Some(Smb1FlagpoleGlitchKind::Unclassified)
        );
        assert!(!evidence.flagpole_glitch_kind_confirmed);
        assert_eq!(
            evidence.post_contact_outcome,
            Smb1FlagpolePostContactOutcome::HighContactNoWalkBounded
        );
        assert!(!evidence.post_contact_completion_observed);
        assert!(evidence.post_contact_verification_complete);
    }

    #[test]
    fn post_contact_verifier_rejects_walk_after_early_stable_window() {
        let (mut evidence, contact) = glitch_contact_evidence(SMB1_FLAGPOLE_FULL_MIN_Y);
        let mut verifier = Smb1PostContactVerifier::new(evidence, contact);
        verifier.observe(Smb1FrameState {
            frame: 12,
            engine_subroutine: 5,
            player_state: 3,
            player_x: contact.player_x,
            ..contact
        });
        for frame in 13..=19 {
            verifier.observe(Smb1FrameState {
                frame,
                engine_subroutine: 5,
                player_state: 0,
                player_x: contact.player_x,
                ..contact
            });
        }
        assert!(!verifier.complete);

        verifier.observe(Smb1FrameState {
            frame: 20,
            engine_subroutine: 5,
            player_state: 0,
            player_x: contact.player_x.wrapping_add(1),
            ..contact
        });
        verifier.apply_to(&mut evidence);

        assert_eq!(
            evidence.flagpole_glitch_kind,
            Some(Smb1FlagpoleGlitchKind::Unclassified)
        );
        assert!(!evidence.flagpole_glitch_kind_confirmed);
        assert_eq!(evidence.rightward_walk_frames_observed, 1);
        assert_eq!(
            evidence.post_contact_outcome,
            Smb1FlagpolePostContactOutcome::HighContactWithWalk
        );
        assert!(evidence.post_contact_verification_complete);
    }

    #[test]
    fn unclassified_contact_does_not_claim_post_contact_proof() {
        assert!(!super::glitch_kind_confirmed_without_post_contact(
            Smb1FinishVariant::UnclassifiedFlagpoleContact
        ));
        assert!(
            !super::post_contact_verification_complete_without_post_contact(
                Smb1FinishVariant::UnclassifiedFlagpoleContact
            )
        );
    }

    #[test]
    fn post_contact_verifier_rejects_full_when_walk_starts_after_climb_state() {
        let (mut evidence, contact) = glitch_contact_evidence(SMB1_FLAGPOLE_FULL_MIN_Y);
        let mut verifier = Smb1PostContactVerifier::new(evidence, contact);
        verifier.observe(Smb1FrameState {
            frame: 12,
            engine_subroutine: 5,
            player_state: 3,
            player_x: contact.player_x,
            ..contact
        });
        verifier.observe(Smb1FrameState {
            frame: 13,
            engine_subroutine: 5,
            player_state: 0,
            player_x: contact.player_x.wrapping_add(1),
            ..contact
        });
        verifier.apply_to(&mut evidence);

        assert_eq!(
            evidence.flagpole_glitch_kind,
            Some(Smb1FlagpoleGlitchKind::Unclassified)
        );
        assert!(!evidence.flagpole_glitch_kind_confirmed);
        assert_eq!(evidence.rightward_walk_frames_observed, 1);
        assert!(evidence.post_contact_verification_complete);
    }

    #[test]
    fn post_contact_verifier_rejects_high_contact_followed_by_death() {
        let (mut evidence, contact) = glitch_contact_evidence(SMB1_FLAGPOLE_FULL_MIN_Y);
        let mut verifier = Smb1PostContactVerifier::new(evidence, contact);
        verifier.observe(Smb1FrameState {
            frame: 12,
            engine_subroutine: 5,
            player_state: 3,
            ..contact
        });
        verifier.observe(Smb1FrameState {
            frame: 13,
            engine_subroutine: 11,
            ..contact
        });
        verifier.apply_to(&mut evidence);

        assert_eq!(
            evidence.flagpole_glitch_kind,
            Some(Smb1FlagpoleGlitchKind::Unclassified)
        );
        assert!(!evidence.flagpole_glitch_kind_confirmed);
        assert!(evidence.post_contact_damage_or_death_observed);
        assert_eq!(
            evidence.post_contact_outcome,
            Smb1FlagpolePostContactOutcome::InvalidatedByDamageOrDeath
        );
        assert!(evidence.post_contact_verification_complete);
    }

    #[test]
    fn post_contact_verifier_stays_incomplete_when_input_ends_early() {
        let (mut evidence, contact) = glitch_contact_evidence(SMB1_FLAGPOLE_FULL_MIN_Y);
        let mut verifier = Smb1PostContactVerifier::new(evidence, contact);
        verifier.observe(Smb1FrameState {
            frame: 12,
            engine_subroutine: 5,
            player_state: 3,
            ..contact
        });
        verifier.apply_to(&mut evidence);

        assert_eq!(
            evidence.flagpole_glitch_kind,
            Some(Smb1FlagpoleGlitchKind::Unclassified)
        );
        assert!(!evidence.flagpole_glitch_kind_confirmed);
        assert!(!evidence.post_contact_verification_complete);
    }

    #[test]
    fn run_timeline_attaches_bounded_post_contact_summary() {
        let (evidence, contact) = glitch_contact_evidence(SMB1_FLAGPOLE_PARTIAL_MIN_Y);
        let mut collector = test_run_collector(contact);
        assert!(collector.observe_state(contact, test_milestone(contact.frame), Some(evidence)));
        collector.observe_pending_flagpole(Smb1FrameState {
            frame: 12,
            engine_subroutine: 5,
            player_state: 3,
            player_x: 10,
            ..contact
        });
        collector.observe_pending_flagpole(Smb1FrameState {
            frame: 13,
            engine_subroutine: 5,
            player_state: 3,
            player_x: 11,
            ..contact
        });
        collector.observe_pending_flagpole(Smb1FrameState {
            frame: 14,
            engine_subroutine: 5,
            player_state: 0,
            player_x: 11,
            ..contact
        });

        let attached = collector.events[0]
            .finish_evidence
            .expect("flag event evidence");
        assert_eq!(
            attached.flagpole_glitch_kind,
            Some(Smb1FlagpoleGlitchKind::Partial)
        );
        assert!(attached.post_contact_verification_complete);
        assert_eq!(attached.rightward_walk_frames_observed, 1);
    }

    #[test]
    fn run_timeline_preserves_full_proof_across_expected_course_load() {
        let (evidence, contact) = glitch_contact_evidence(SMB1_FLAGPOLE_FULL_MIN_Y);
        let mut collector = test_run_collector(contact);
        assert!(collector.observe_state(contact, test_milestone(contact.frame), Some(evidence)));
        collector.observe_pending_flagpole(Smb1FrameState {
            frame: 12,
            engine_subroutine: 5,
            player_state: 3,
            player_x: contact.player_x,
            ..contact
        });
        collector.observe_pending_flagpole(Smb1FrameState {
            frame: 13,
            engine_subroutine: 5,
            player_state: 0,
            player_x: contact.player_x,
            ..contact
        });

        let next_course = Smb1FrameState {
            frame: 14,
            world_number: contact.world_number,
            level_number: contact.level_number,
            area_number: contact.area_number.wrapping_add(1),
            area_type: contact.area_type,
            engine_subroutine: 5,
            operation_mode: 1,
            operation_task: 3,
            player_state: 0,
            player_x: contact.player_x,
            ..contact
        };
        let transition = finish_evidence_for_boundary(contact, next_course)
            .expect("course-load transition evidence");
        assert_eq!(
            transition.variant,
            Smb1FinishVariant::NextLevelTransitionWithoutFlagpole
        );
        assert!(collector.observe_state(next_course, test_milestone(14), Some(transition)));
        assert_eq!(collector.events.len(), 2);
        assert!(collector.pending_flagpole.is_some());

        let completion = Smb1FrameState {
            frame: 15,
            operation_task: 2,
            ..next_course
        };
        collector.observe_pending_flagpole(completion);
        assert!(collector.pending_flagpole.is_none());
        let attached = collector.events[0]
            .finish_evidence
            .expect("flag event evidence");
        assert_eq!(
            attached.flagpole_glitch_kind,
            Some(Smb1FlagpoleGlitchKind::Full)
        );
        assert_eq!(
            attached.post_contact_outcome,
            Smb1FlagpolePostContactOutcome::ConfirmedFull
        );
        assert_eq!(attached.post_contact_frames_observed, 3);
        assert!(attached.post_contact_completion_observed);
        assert!(!attached.post_contact_damage_or_death_observed);
        assert!(attached.post_contact_verification_complete);
        assert_eq!(
            attached
                .course_transition_milestone
                .expect("paired transition milestone")
                .frame,
            14
        );
        assert_eq!(
            attached.course_transition_course,
            Some(next_course.course_identity())
        );
        assert_eq!(attached.frames_from_contact_to_course_transition, Some(3));
        let serialized = serde_json::to_value(attached).expect("finish evidence serializes");
        assert_eq!(serialized["course_transition_milestone"]["frame"], 14);
        assert_eq!(serialized["frames_from_contact_to_course_transition"], 3);
    }

    #[test]
    fn run_timeline_attaches_transition_to_normal_flag_touch() {
        let previous = Smb1FrameState {
            frame: 40,
            operation_mode: 1,
            operation_task: 3,
            engine_subroutine: 8,
            player_state: 0,
            world_number: 1,
            level_number: 0,
            area_number: 0,
            area_type: 0,
            flagpole_collision_y: 0x20,
            ..Default::default()
        };
        let contact = Smb1FrameState {
            frame: 41,
            engine_subroutine: 4,
            player_state: 3,
            flagpole_collision_y: 0x80,
            ..previous
        };
        let evidence =
            finish_evidence_for_boundary(previous, contact).expect("normal flag touch evidence");
        assert_eq!(evidence.variant, Smb1FinishVariant::NormalFlagpole);
        let mut collector = test_run_collector(previous);
        assert!(collector.observe_state(contact, test_milestone(41), Some(evidence)));

        let next_course = Smb1FrameState {
            frame: 99,
            level_number: 1,
            area_number: 1,
            engine_subroutine: 5,
            operation_task: 3,
            player_state: 0,
            ..contact
        };
        let transition = finish_evidence_for_boundary(contact, next_course)
            .expect("normal flag transition evidence");
        assert_eq!(
            transition.variant,
            Smb1FinishVariant::NextLevelTransitionWithoutFlagpole
        );
        assert!(collector.observe_state(next_course, test_milestone(99), Some(transition)));

        let attached = collector.events[0]
            .finish_evidence
            .expect("normal flag event evidence");
        assert_eq!(attached.variant, Smb1FinishVariant::NormalFlagpole);
        assert_eq!(
            attached
                .course_transition_milestone
                .expect("paired transition milestone")
                .frame,
            99
        );
        assert_eq!(
            attached.course_transition_course,
            Some(next_course.course_identity())
        );
        assert_eq!(attached.frames_from_contact_to_course_transition, Some(58));
    }

    #[test]
    fn run_timeline_attaches_transition_to_unclassified_flag_touch() {
        let (mut evidence, contact) = glitch_contact_evidence(SMB1_FLAGPOLE_PARTIAL_MIN_Y);
        evidence.variant = Smb1FinishVariant::UnclassifiedFlagpoleContact;
        evidence.flagpole_glitch_kind = Some(Smb1FlagpoleGlitchKind::Unclassified);
        evidence.flagpole_glitch_kind_confirmed = false;
        let mut collector = test_run_collector(contact);
        assert!(collector.observe_state(contact, test_milestone(contact.frame), Some(evidence)));

        let next_course = Smb1FrameState {
            frame: 80,
            area_number: contact.area_number.wrapping_add(1),
            engine_subroutine: 5,
            operation_task: 3,
            player_state: 0,
            ..contact
        };
        let transition = finish_evidence_for_boundary(contact, next_course)
            .expect("unclassified flag transition evidence");
        assert!(collector.observe_state(next_course, test_milestone(80), Some(transition)));

        let attached = collector.events[0]
            .finish_evidence
            .expect("unclassified flag event evidence");
        assert_eq!(
            attached.variant,
            Smb1FinishVariant::UnclassifiedFlagpoleContact
        );
        assert_eq!(attached.frames_from_contact_to_course_transition, Some(69));
        assert_eq!(
            attached
                .course_transition_milestone
                .expect("paired transition milestone")
                .frame,
            80
        );
    }

    #[test]
    fn run_timeline_invalidates_stale_course_handoff_proof() {
        let (evidence, contact) = glitch_contact_evidence(SMB1_FLAGPOLE_FULL_MIN_Y);
        let mut collector = test_run_collector(contact);
        assert!(collector.observe_state(contact, test_milestone(contact.frame), Some(evidence)));
        collector.observe_pending_flagpole(Smb1FrameState {
            frame: 12,
            engine_subroutine: 5,
            player_state: 0,
            player_x: contact.player_x,
            ..contact
        });

        let next_course = Smb1FrameState {
            frame: 13,
            area_number: contact.area_number.wrapping_add(1),
            engine_subroutine: 5,
            operation_mode: 1,
            operation_task: 3,
            player_state: 0,
            player_x: contact.player_x,
            ..contact
        };
        let transition = finish_evidence_for_boundary(contact, next_course)
            .expect("course-load transition evidence");
        assert!(collector.observe_state(next_course, test_milestone(13), Some(transition)));

        let stale = Smb1FrameState {
            frame: 14,
            operation_task: 3,
            ..next_course
        };
        collector.observe_pending_flagpole(stale);
        assert!(collector.pending_flagpole.is_none());
        let attached = collector.events[0]
            .finish_evidence
            .expect("flag event evidence");
        assert_eq!(
            attached.post_contact_outcome,
            Smb1FlagpolePostContactOutcome::InvalidatedByDamageOrDeath
        );
        assert!(!attached.flagpole_glitch_kind_confirmed);
    }

    #[test]
    fn classifies_level_exit_without_flagpole() {
        let death_previous = Smb1FrameState {
            frame: 20,
            operation_mode: 1,
            operation_task: 3,
            engine_subroutine: 11,
            player_state: 1,
            ..Default::default()
        };
        let death_current = Smb1FrameState {
            frame: 21,
            operation_task: 0,
            engine_subroutine: 0,
            ..death_previous
        };
        let death =
            finish_evidence_for_boundary(death_previous, death_current).expect("death evidence");
        assert_eq!(
            death.variant,
            Smb1FinishVariant::DeathOrRestartWithoutFlagpole
        );

        let transition_previous = Smb1FrameState {
            engine_subroutine: 5,
            player_state: 3,
            ..death_previous
        };
        let transition = finish_evidence_for_boundary(transition_previous, death_current)
            .expect("transition evidence");
        assert_eq!(
            transition.variant,
            Smb1FinishVariant::NextLevelTransitionWithoutFlagpole
        );
    }

    fn test_run_collector(previous: Smb1FrameState) -> Smb1RunTimelineCollector {
        Smb1RunTimelineCollector {
            previous,
            events: Vec::new(),
            next_attempt: 1,
            current_attempt: 0,
            last_event_key: None,
            termination: None,
            final_clear_frame: None,
            final_endpoint: None,
            final_state: previous,
            pending_flagpole: None,
            pending_flagpole_transition: None,
        }
    }

    fn test_milestone(frame: u64) -> Smb1Milestone {
        Smb1Milestone {
            frame,
            ..Default::default()
        }
    }

    #[test]
    fn run_timeline_continues_after_death_and_records_retry() {
        let initial = Smb1FrameState {
            frame: 10,
            operation_mode: 1,
            operation_task: 2,
            engine_subroutine: 0,
            world_number: 0,
            level_number: 0,
            area_number: 0,
            area_type: 0,
            ..Default::default()
        };
        let mut collector = test_run_collector(initial);
        let start = Smb1FrameState {
            frame: 11,
            operation_mode: 1,
            operation_task: 3,
            engine_subroutine: 7,
            ..initial
        };
        assert!(collector.observe_state(start, test_milestone(11), None));

        let dying = Smb1FrameState {
            frame: 20,
            operation_mode: 1,
            operation_task: 3,
            engine_subroutine: 11,
            player_state: 1,
            ..start
        };
        assert!(!collector.observe_state(dying, test_milestone(20), None));
        let restart = Smb1FrameState {
            frame: 21,
            operation_task: 0,
            engine_subroutine: 0,
            ..dying
        };
        let death = finish_evidence_for_boundary(dying, restart).expect("death evidence");
        assert!(collector.observe_state(restart, test_milestone(21), Some(death)));
        let retry = Smb1FrameState {
            frame: 30,
            operation_task: 3,
            engine_subroutine: 7,
            ..restart
        };
        assert!(collector.observe_state(retry, test_milestone(30), None));

        let kinds = collector
            .events
            .iter()
            .map(|event| event.kind)
            .collect::<Vec<_>>();
        assert_eq!(
            kinds,
            vec![
                Smb1RunEventKind::LevelStart,
                Smb1RunEventKind::DeathOrRestart,
                Smb1RunEventKind::LevelStart,
            ]
        );
        assert_eq!(collector.events[0].attempt, 1);
        assert_eq!(collector.events[2].attempt, 2);
        assert_eq!(collector.termination, None);
    }

    #[test]
    fn run_timeline_keeps_intermediate_victory_separate_from_final_clear() {
        let intermediate = Smb1FrameState {
            frame: 40,
            operation_mode: 1,
            operation_task: 0,
            engine_subroutine: 5,
            world_number: 0,
            level_number: 3,
            area_number: 2,
            area_type: 3,
            ..Default::default()
        };
        let mut collector = test_run_collector(intermediate);
        let ordinary_victory = Smb1FrameState {
            frame: 41,
            operation_mode: super::VICTORY_MODE,
            ..intermediate
        };
        assert!(collector.observe_state(ordinary_victory, test_milestone(41), None));
        assert_eq!(collector.events[0].kind, Smb1RunEventKind::VictoryMode);
        assert_eq!(collector.termination, None);

        let final_level = Smb1FrameState {
            frame: 50,
            operation_mode: 1,
            operation_task: 0,
            engine_subroutine: 5,
            world_number: super::FINAL_WORLD_NUMBER,
            level_number: super::FINAL_LEVEL_NUMBER,
            area_number: 2,
            area_type: super::FINAL_CASTLE_AREA_TYPE,
            ..Default::default()
        };
        let mut final_collector = test_run_collector(final_level);
        let final_victory = Smb1FrameState {
            frame: 51,
            operation_mode: super::VICTORY_MODE,
            ..final_level
        };
        assert!(final_collector.observe_state(final_victory, test_milestone(51), None));
        assert_eq!(
            final_collector.events[0].kind,
            Smb1RunEventKind::FinalVictory
        );
        assert_eq!(
            final_collector.termination,
            Some(Smb1RunTermination::FinalVictory)
        );
        assert_eq!(final_collector.final_clear_frame, Some(51));
        assert_eq!(final_collector.final_endpoint.unwrap().level, 3);
    }

    #[test]
    fn run_timeline_marks_source_exhaustion_as_negative_outcome() {
        let state = Smb1FrameState {
            frame: 12,
            operation_mode: 1,
            operation_task: 3,
            engine_subroutine: 7,
            ..Default::default()
        };
        let mut collector = test_run_collector(state);
        collector.finish_source_exhaustion();
        assert_eq!(
            collector.termination,
            Some(Smb1RunTermination::SourceExhaustion)
        );
        assert_eq!(collector.events[0].kind, Smb1RunEventKind::SourceExhaustion);
        assert!(collector.events[0].terminal);
    }

    #[test]
    fn run_timeline_coalesces_repeated_transition_boundaries() {
        let previous = Smb1FrameState {
            frame: 20,
            operation_mode: 1,
            operation_task: 3,
            engine_subroutine: 5,
            world_number: 0,
            level_number: 0,
            area_number: 0,
            area_type: 1,
            ..Default::default()
        };
        let mut collector = test_run_collector(previous);
        let transition = Smb1FrameState {
            frame: 21,
            operation_task: 0,
            ..previous
        };
        let evidence =
            finish_evidence_for_boundary(previous, transition).expect("transition evidence");
        assert!(collector.observe_state(transition, test_milestone(21), Some(evidence)));

        let repeated = Smb1FrameState {
            frame: 22,
            ..transition
        };
        let repeated_evidence = finish_evidence_for_boundary(transition, repeated)
            .expect("repeated transition evidence");
        assert!(collector.observe_state(repeated, test_milestone(22), Some(repeated_evidence)));
        assert_eq!(collector.events.len(), 1);
        assert_eq!(collector.events[0].milestone.frame, 21);
    }

    #[test]
    fn run_timeline_attaches_next_course_transition_to_flag_touch() {
        let previous = Smb1FrameState {
            frame: 100,
            operation_mode: 1,
            operation_task: 3,
            engine_subroutine: 8,
            player_state: 1,
            world_number: 3,
            level_number: 0,
            area_number: 0,
            area_type: 0,
            ..Default::default()
        };
        let contact = Smb1FrameState {
            frame: 101,
            engine_subroutine: 4,
            player_state: 3,
            flagpole_collision_y: SMB1_FLAGPOLE_PARTIAL_MIN_Y,
            ..previous
        };
        let contact_evidence =
            finish_evidence_for_boundary(previous, contact).expect("flag touch evidence");
        assert_eq!(contact_evidence.variant, Smb1FinishVariant::FlagpoleGlitch);
        let mut collector = test_run_collector(previous);
        assert!(collector.observe_state(
            contact,
            test_milestone(contact.frame),
            Some(contact_evidence),
        ));
        let unpaired_serialized = serde_json::to_value(
            collector.events[0]
                .finish_evidence
                .expect("unpaired flag evidence"),
        )
        .expect("unpaired evidence serializes");
        assert!(unpaired_serialized["course_transition_milestone"].is_null());
        assert!(unpaired_serialized["course_transition_course"].is_null());
        assert!(unpaired_serialized["frames_from_contact_to_course_transition"].is_null());

        // A same-course task boundary is not the outcome boundary. It must
        // not consume the pending pairing; the following identity change is
        // the transition that controls the measured end-level cost.
        let same_course_task_drop = Smb1FrameState {
            frame: 110,
            engine_subroutine: 5,
            operation_task: 0,
            player_state: 0,
            ..contact
        };
        let same_course_evidence = finish_evidence_for_boundary(contact, same_course_task_drop)
            .expect("same-course task evidence");
        assert!(collector.observe_state(
            same_course_task_drop,
            test_milestone(same_course_task_drop.frame),
            Some(same_course_evidence),
        ));

        let repeated_same_course_task_drop = Smb1FrameState {
            frame: 111,
            operation_task: 1,
            ..same_course_task_drop
        };
        let repeated_same_course_evidence =
            finish_evidence_for_boundary(same_course_task_drop, repeated_same_course_task_drop)
                .expect("repeated same-course transition evidence");
        assert!(collector.observe_state(
            repeated_same_course_task_drop,
            test_milestone(repeated_same_course_task_drop.frame),
            Some(repeated_same_course_evidence),
        ));
        assert!(collector.pending_flagpole_transition.is_some());

        let next_course = Smb1FrameState {
            frame: 716,
            operation_task: 3,
            engine_subroutine: 5,
            player_state: 0,
            level_number: 1,
            area_number: 1,
            ..repeated_same_course_task_drop
        };
        let next_course_evidence =
            finish_evidence_for_boundary(repeated_same_course_task_drop, next_course)
                .expect("next-course transition evidence");
        assert!(collector.observe_state(
            next_course,
            test_milestone(next_course.frame),
            Some(next_course_evidence),
        ));

        let flag_event = collector
            .events
            .iter()
            .find(|event| event.kind == Smb1RunEventKind::FlagTouch)
            .expect("flag event");
        let evidence = flag_event.finish_evidence.expect("flag evidence");
        assert_eq!(
            evidence
                .course_transition_milestone
                .expect("paired transition milestone")
                .frame,
            716
        );
        assert_eq!(
            evidence.course_transition_course,
            Some(next_course.course_identity())
        );
        assert_eq!(evidence.frames_from_contact_to_course_transition, Some(615));
    }

    #[test]
    fn run_timeline_does_not_pair_transition_after_death_or_out_of_order_event() {
        let previous = Smb1FrameState {
            frame: 100,
            operation_mode: 1,
            operation_task: 3,
            engine_subroutine: 8,
            player_state: 1,
            world_number: 3,
            level_number: 0,
            area_number: 0,
            area_type: 0,
            ..Default::default()
        };
        let contact = Smb1FrameState {
            frame: 101,
            engine_subroutine: 4,
            player_state: 3,
            flagpole_collision_y: SMB1_FLAGPOLE_PARTIAL_MIN_Y,
            ..previous
        };
        let mut collector = test_run_collector(previous);
        let contact_evidence =
            finish_evidence_for_boundary(previous, contact).expect("flag touch evidence");
        assert!(collector.observe_state(
            contact,
            test_milestone(contact.frame),
            Some(contact_evidence),
        ));

        let dying = Smb1FrameState {
            frame: 120,
            engine_subroutine: 11,
            player_state: 1,
            ..contact
        };
        let restart = Smb1FrameState {
            frame: 121,
            operation_task: 0,
            engine_subroutine: 0,
            ..dying
        };
        let death_evidence = finish_evidence_for_boundary(dying, restart).expect("death evidence");
        assert!(collector.observe_state(
            restart,
            test_milestone(restart.frame),
            Some(death_evidence),
        ));

        let transition = Smb1FrameState {
            frame: 130,
            operation_task: 3,
            engine_subroutine: 5,
            player_state: 0,
            level_number: 1,
            area_number: 1,
            ..restart
        };
        let transition_evidence =
            finish_evidence_for_boundary(restart, transition).expect("transition evidence");
        assert!(collector.observe_state(
            transition,
            test_milestone(transition.frame),
            Some(transition_evidence),
        ));

        let flag_event = collector
            .events
            .iter()
            .find(|event| event.kind == Smb1RunEventKind::FlagTouch)
            .expect("flag event");
        let evidence = flag_event.finish_evidence.expect("flag evidence");
        assert!(evidence.course_transition_milestone.is_none());
        assert!(evidence.course_transition_course.is_none());
        assert!(evidence.frames_from_contact_to_course_transition.is_none());
    }

    #[test]
    fn run_timeline_rejects_out_of_order_course_transition() {
        let previous = Smb1FrameState {
            frame: 100,
            operation_mode: 1,
            operation_task: 3,
            engine_subroutine: 8,
            player_state: 1,
            world_number: 3,
            level_number: 0,
            area_number: 0,
            area_type: 0,
            ..Default::default()
        };
        let contact = Smb1FrameState {
            frame: 101,
            engine_subroutine: 4,
            player_state: 3,
            flagpole_collision_y: SMB1_FLAGPOLE_PARTIAL_MIN_Y,
            ..previous
        };
        let mut collector = test_run_collector(previous);
        let contact_evidence =
            finish_evidence_for_boundary(previous, contact).expect("flag touch evidence");
        assert!(collector.observe_state(
            contact,
            test_milestone(contact.frame),
            Some(contact_evidence),
        ));

        let out_of_order_transition = Smb1FrameState {
            frame: 90,
            operation_task: 3,
            engine_subroutine: 5,
            player_state: 0,
            level_number: 1,
            area_number: 1,
            ..contact
        };
        let transition_evidence = finish_evidence_for_boundary(contact, out_of_order_transition)
            .expect("transition evidence");
        assert!(collector.observe_state(
            out_of_order_transition,
            test_milestone(out_of_order_transition.frame),
            Some(transition_evidence),
        ));

        let flag_event = collector
            .events
            .iter()
            .find(|event| event.kind == Smb1RunEventKind::FlagTouch)
            .expect("flag event");
        let evidence = flag_event.finish_evidence.expect("flag evidence");
        assert!(evidence.course_transition_milestone.is_none());
        assert!(evidence.course_transition_course.is_none());
        assert!(evidence.frames_from_contact_to_course_transition.is_none());
    }

    #[test]
    fn run_timeline_rejects_uninitialized_destination_course() {
        let previous = Smb1FrameState {
            frame: 100,
            operation_mode: 1,
            operation_task: 3,
            engine_subroutine: 8,
            player_state: 1,
            world_number: 3,
            level_number: 0,
            area_number: 0,
            area_type: 0,
            ..Default::default()
        };
        let contact = Smb1FrameState {
            frame: 101,
            engine_subroutine: 4,
            player_state: 3,
            flagpole_collision_y: SMB1_FLAGPOLE_PARTIAL_MIN_Y,
            ..previous
        };
        let mut collector = test_run_collector(previous);
        let contact_evidence =
            finish_evidence_for_boundary(previous, contact).expect("flag touch evidence");
        assert!(collector.observe_state(
            contact,
            test_milestone(contact.frame),
            Some(contact_evidence),
        ));

        let uninitialized_destination = Smb1FrameState {
            frame: 130,
            level_number: u8::MAX,
            area_number: 1,
            engine_subroutine: 5,
            operation_task: 3,
            player_state: 0,
            ..contact
        };
        let transition = finish_evidence_for_boundary(contact, uninitialized_destination)
            .expect("uninitialized transition evidence");
        assert!(collector.observe_state(
            uninitialized_destination,
            test_milestone(uninitialized_destination.frame),
            Some(transition),
        ));

        let evidence = collector.events[0].finish_evidence.expect("flag evidence");
        assert!(evidence.course_transition_milestone.is_none());
        assert!(evidence.course_transition_course.is_none());
        assert!(evidence.frames_from_contact_to_course_transition.is_none());
        assert!(collector.pending_flagpole_transition.is_none());
    }

    #[test]
    fn run_timeline_ignores_uninitialized_startup_transition() {
        let previous = Smb1FrameState {
            world_number: 0,
            level_number: u8::MAX,
            area_number: 0,
            area_type: u8::MAX,
            ..Default::default()
        };
        let current = Smb1FrameState {
            frame: 4,
            ..previous
        };

        assert!(finish_evidence_for_boundary(previous, current).is_none());
        let mut collector = test_run_collector(previous);
        assert!(!collector.observe_state(current, test_milestone(4), None));
        assert!(collector.events.is_empty());
    }

    #[test]
    fn run_comparison_flags_divergent_executed_frame_counts() {
        let timeline = |input_frames: usize,
                        executed_frames: usize,
                        final_outcome: Smb1RunTermination|
         -> Smb1RunTimeline {
            Smb1RunTimeline {
                schema: "nes-smb1-run-timeline",
                schema_version: 6,
                profile_version: SMB1_TIMING_PROFILE_VERSION,
                rom_sha256: "rom".to_string(),
                source_sha256: "source".to_string(),
                initial_state_provenance: super::Smb1InitialStateProvenance::clean_reset(None),
                source_initial_state_sha256: None,
                validation_scope: "clean-reset-full-replay",
                frame_phase: FrameDriverConfig::default().phase_summary(),
                input_frames,
                executed_frames,
                final_outcome,
                final_clear_frame: None,
                full_run_clear: false,
                final_endpoint: None,
                events: Vec::new(),
                final_state: Smb1FrameState::default(),
                termination_trigger: "test",
            }
        };

        let comparison = super::compare_smb1_runs(
            timeline(17_882, 17_882, Smb1RunTermination::SourceExhaustion),
            timeline(17_883, 9_444, Smb1RunTermination::GameOver),
        )
        .expect("run comparison");
        assert!(comparison.gates.full_run_frame_count_close.is_pass());
        assert_eq!(comparison.happylee_minus_maru_executed_frames, Some(-8_438));
        assert!(!comparison.gates.executed_frame_count_close.is_pass());
        assert!(!comparison.gates.complete.is_pass());
        assert!(comparison
            .comparison_warning
            .as_deref()
            .expect("divergence warning")
            .contains("executed frame counts diverge too much"));
        let json = serde_json::to_value(&comparison).expect("comparison serializes");
        assert_eq!(json["schema_version"], 8);
        assert_eq!(json["full_run_frame_count_close"], true);
        assert_eq!(json["executed_frame_count_close"], false);
        assert_eq!(json["profile_version_match"], true);
        assert!(json.get("gates").is_none());

        let mut phase_different = timeline(17_883, 17_883, Smb1RunTermination::SourceExhaustion);
        phase_different.frame_phase = FrameDriverConfig::after_boundary(20, 0)
            .expect("valid phase")
            .phase_summary();
        let phase_comparison = super::compare_smb1_runs(
            timeline(17_882, 17_882, Smb1RunTermination::SourceExhaustion),
            phase_different,
        )
        .expect("phase comparison");
        assert!(!phase_comparison.gates.frame_phase_match.is_pass());
        assert!(!phase_comparison.gates.complete.is_pass());
        assert!(phase_comparison
            .comparison_warning
            .expect("phase warning")
            .contains("frame handoff phases differ"));

        let mut profile_different = timeline(17_883, 17_883, Smb1RunTermination::SourceExhaustion);
        profile_different.profile_version = SMB1_TIMING_PROFILE_VERSION.saturating_sub(1);
        let profile_comparison = super::compare_smb1_runs(
            timeline(17_882, 17_882, Smb1RunTermination::SourceExhaustion),
            profile_different,
        )
        .expect("profile comparison");
        assert!(!profile_comparison.gates.profile_version_match.is_pass());
        assert!(!profile_comparison.gates.complete.is_pass());
        assert!(profile_comparison
            .comparison_warning
            .expect("profile warning")
            .contains("timing profile revisions differ"));
    }

    #[test]
    fn run_comparison_ignores_different_embedded_state_metadata() {
        let timeline = |initial_state: Option<&str>| Smb1RunTimeline {
            schema: "nes-smb1-run-timeline",
            schema_version: 6,
            profile_version: SMB1_TIMING_PROFILE_VERSION,
            rom_sha256: "rom".to_string(),
            source_sha256: "source".to_string(),
            initial_state_provenance: super::Smb1InitialStateProvenance {
                applied_initial_state: super::Smb1AppliedInitialState::CleanReset,
                embedded_initial_state_sha256: initial_state.map(ToString::to_string),
            },
            source_initial_state_sha256: initial_state.map(ToString::to_string),
            validation_scope: "clean-reset-full-replay",
            frame_phase: FrameDriverConfig::default().phase_summary(),
            input_frames: 10,
            executed_frames: 10,
            final_outcome: Smb1RunTermination::SourceExhaustion,
            final_clear_frame: None,
            full_run_clear: false,
            final_endpoint: None,
            events: Vec::new(),
            final_state: Smb1FrameState::default(),
            termination_trigger: "test",
        };
        let comparison = super::compare_smb1_runs(timeline(None), timeline(Some("embedded-fcs")))
            .expect("run comparison");
        assert!(comparison.gates.applied_initial_state_match.is_pass());
        assert!(!comparison.gates.embedded_initial_state_match.is_pass());
        assert!(comparison.gates.initial_state_provenance_match.is_pass());
        assert!(!comparison.gates.complete.is_pass());
        assert!(!comparison
            .comparison_warning
            .unwrap_or_default()
            .contains("initial-state provenance"));
    }

    #[test]
    fn run_comparison_rejects_different_applied_state() {
        let timeline = |applied_initial_state| Smb1RunTimeline {
            schema: "nes-smb1-run-timeline",
            schema_version: 6,
            profile_version: SMB1_TIMING_PROFILE_VERSION,
            rom_sha256: "rom".to_string(),
            source_sha256: "source".to_string(),
            initial_state_provenance: super::Smb1InitialStateProvenance {
                applied_initial_state,
                embedded_initial_state_sha256: None,
            },
            source_initial_state_sha256: None,
            validation_scope: "clean-reset-full-replay",
            frame_phase: FrameDriverConfig::default().phase_summary(),
            input_frames: 10,
            executed_frames: 10,
            final_outcome: Smb1RunTermination::SourceExhaustion,
            final_clear_frame: None,
            full_run_clear: false,
            final_endpoint: None,
            events: Vec::new(),
            final_state: Smb1FrameState::default(),
            termination_trigger: "test",
        };
        let comparison = super::compare_smb1_runs(
            timeline(super::Smb1AppliedInitialState::CleanReset),
            timeline(super::Smb1AppliedInitialState::AppliedState {
                sha256: "applied-state".to_string(),
            }),
        )
        .expect("run comparison");
        assert!(!comparison.gates.applied_initial_state_match.is_pass());
        assert!(!comparison.gates.initial_state_provenance_match.is_pass());
        assert!(!comparison.gates.complete.is_pass());
        assert!(comparison
            .comparison_warning
            .expect("provenance warning")
            .contains("applied initial-state provenance differs"));
    }

    #[test]
    fn execution_bound_keeps_finish_precedence_and_reports_source_exhaustion() {
        assert_eq!(
            super::execution_end_for_frame(true, 5_427, Some(5_427)),
            Some(Smb1ExecutionEnd::FinishObserved)
        );
        assert_eq!(
            super::execution_end_for_frame(false, 5_427, Some(5_427)),
            None
        );
        assert_eq!(
            super::execution_end_for_frame(false, 5_428, Some(5_427)),
            Some(Smb1ExecutionEnd::EvaluationBoundReached)
        );
        assert_eq!(Smb1ExecutionEnd::InputExhausted.as_str(), "input_exhausted");
    }

    #[test]
    fn report_schema_is_stable() {
        let report = Smb1TimingReport {
            schema: "nes-smb1-timing",
            profile_version: SMB1_TIMING_PROFILE_VERSION,
            rom_sha256: "rom".to_string(),
            source_sha256: "source".to_string(),
            initial_state_provenance: super::Smb1InitialStateProvenance::clean_reset(None),
            validation_scope: "clean-reset-full-replay",
            checkpoint: None,
            input_frames: 1,
            executed_frames: 1,
            evaluation_bound_frame: None,
            termination_reason: "input_exhausted",
            legality_mode: "strict-no-contradictory-directions".to_string(),
            frame_phase: FrameDriverConfig::default().phase_summary(),
            target_level: None,
            endpoint_profile: super::Smb1EndpointProfile::Flagpole,
            result_boundary: super::Smb1ResultBoundary::FlagContact,
            level_start_frame: Some(1),
            endpoint_frame: Some(2),
            flag_touch_frame: Some(2),
            frames_from_level_start_to_flag: Some(1),
            frames_from_level_start_to_endpoint: Some(1),
            frame_rule_timing: None,
            level_start_milestone: None,
            flag_touch_milestone: None,
            endpoint_milestone: None,
            finish_variant: None,
            finish_evidence: None,
            exit_phase_evidence: None,
            endpoint_object_evidence: None,
            fish_interactions: Smb1FishInteractionSummary::default(),
            cpu_cycles_from_level_start_to_flag: None,
            ppu_dots_from_level_start_to_flag: None,
            cpu_cycles_from_level_start_to_endpoint: None,
            ppu_dots_from_level_start_to_endpoint: None,
            level_start_state: None,
            flag_touch_state: None,
            endpoint_state: None,
            final_state: Smb1FrameState {
                frame: 2,
                operation_mode: 1,
                operation_task: 3,
                engine_subroutine: 4,
                player_state: 3,
                player_page: 0,
                player_x: 0,
                player_y: 0,
                player_y_high: 0,
                player_x_speed: 0,
                player_y_speed: 0,
                player_collision_bits: 0,
                area_type: 0,
                screen_left_x: 0,
                player_x_scroll: 0,
                flagpole_collision_y: 0,
                screen_routine_task: 0,
                screen_timer: 0,
                sprite0_hit_detect_flag: 0,
                ppu_status: 0,
                ..Default::default()
            },
            engine_subroutines_seen: vec![4],
            routine_transitions: Vec::new(),
            sampled_states: Vec::new(),
            start_trigger: "start",
            finish_trigger: "finish",
        };
        let json = serde_json::to_string(&report).expect("timing report serializes");
        assert!(json.contains("frames_from_level_start_to_flag"));
        assert!(json.contains("validation_scope"));
        assert!(json.contains("\"result_boundary\":\"flag_contact\""));
        assert!(json.contains("\"exit_phase_evidence\":null"));
    }

    #[test]
    fn checkpoint_identity_is_deterministic_and_rejects_state_drift() {
        let machine = test_machine();
        let target_level = Smb1LevelIdentity { world: 0, area: 0 };
        let checkpoint = smb1_checkpoint_identity(
            &machine,
            &[1; 32],
            &[2; 32],
            target_level,
            LegalityMode::PHYSICAL_CONTROLLER,
        );
        let level_start = Smb1Milestone::default();
        let level_start_state = Smb1FrameState::default();
        let options = super::Smb1SegmentOptions {
            input_frames: 0,
            rom_sha256: [1; 32],
            baseline_source_sha256: [2; 32],
            source_sha256: [3; 32],
            legality_mode: LegalityMode::PHYSICAL_CONTROLLER,
            target_level,
            result_boundary: super::Smb1ResultBoundary::FlagContact,
            checkpoint: checkpoint.clone(),
            level_start_milestone: level_start,
            level_start_state,
            instruction_limit_per_frame: 100,
            evaluation_bound_frame: None,
        };
        let first = measure_smb1_segment_from_checkpoint(&mut machine.clone(), &[], &options)
            .expect("checkpoint continuation");
        let second = measure_smb1_segment_from_checkpoint(&mut machine.clone(), &[], &options)
            .expect("repeat checkpoint continuation");
        assert_eq!(first, second);
        assert_eq!(first.validation_scope, "checkpoint-segment");
        let mut changed = machine;
        changed.state.ram[0] = 1;
        let error = measure_smb1_segment_from_checkpoint(&mut changed, &[], &options)
            .expect_err("state drift must be rejected");
        assert!(error.to_string().contains("state fingerprint mismatch"));
    }

    #[test]
    fn comparison_rejects_mismatched_level_contracts() {
        let report = |target_level: Option<Smb1LevelIdentity>, legality_mode: &str| {
            test_timing_report(
                target_level,
                legality_mode,
                FrameDriverConfig::default().phase_summary(),
            )
        };
        let maru = report(
            Some(Smb1LevelIdentity { world: 3, area: 0 }),
            "strict-no-contradictory-directions",
        );
        let happylee = report(Some(Smb1LevelIdentity { world: 3, area: 1 }), "permissive");
        let mut long_happylee = happylee.clone();
        long_happylee.input_frames = maru.input_frames
            + usize::try_from(super::MAX_COMPARISON_INPUT_FRAME_DELTA).unwrap()
            + 1;
        let comparison = super::compare_smb1_timings(maru, happylee).expect("comparison");
        assert!(!comparison.comparable);
        assert!(comparison.evidence.timing_complete);
        assert!(comparison.evidence.finish_variant_match);
        let warning = comparison.comparison_warning.expect("warning");
        assert!(warning.contains("target level selectors differ"));
        assert!(warning.contains("input legality modes differ"));

        let mut alternate = report(
            Some(Smb1LevelIdentity { world: 3, area: 0 }),
            "strict-no-contradictory-directions",
        );
        alternate.finish_variant = Some(Smb1FinishVariant::FlagpoleGlitch);
        alternate.endpoint_frame = Some(1);
        alternate.frames_from_level_start_to_flag = Some(0);
        alternate.frames_from_level_start_to_endpoint = Some(0);
        let comparison = super::compare_smb1_timings(
            report(
                Some(Smb1LevelIdentity { world: 3, area: 0 }),
                "strict-no-contradictory-directions",
            ),
            alternate,
        )
        .expect("alternate-finish comparison");
        assert_eq!(comparison.happylee_minus_maru_frames, Some(-1));
        assert!(comparison.evidence.timing_complete);
        assert!(!comparison.evidence.finish_variant_match);
        assert!(!comparison.comparable);
        assert!(!comparison.complete);

        let comparison = super::compare_smb1_timings(
            report(
                Some(Smb1LevelIdentity { world: 3, area: 0 }),
                "strict-no-contradictory-directions",
            ),
            long_happylee,
        )
        .expect("long comparison");
        assert!(!comparison.full_run_frame_count_close);
        assert!(!comparison.comparable);
        assert!(comparison
            .comparison_warning
            .expect("length warning")
            .contains("complete source movie lengths differ too much"));
    }

    #[test]
    fn transition_comparison_uses_transition_not_contact() {
        let mut maru = test_timing_report(
            Some(Smb1LevelIdentity { world: 7, area: 1 }),
            "strict-no-contradictory-directions",
            FrameDriverConfig::default().phase_summary(),
        );
        maru.result_boundary = super::Smb1ResultBoundary::CourseTransition;
        maru.flag_touch_frame = Some(200);
        maru.frames_from_level_start_to_flag = Some(100);
        maru.endpoint_frame = Some(500);
        maru.frames_from_level_start_to_endpoint = Some(400);
        let mut faster_contact = maru.clone();
        faster_contact.flag_touch_frame = Some(199);
        faster_contact.frames_from_level_start_to_flag = Some(99);
        let comparison = super::compare_smb1_timings(maru.clone(), faster_contact)
            .expect("transition comparison");
        assert_eq!(comparison.happylee_minus_maru_frames, Some(0));
        assert!(comparison.complete);

        let (mut glitch_evidence, _) = glitch_contact_evidence(SMB1_FLAGPOLE_FULL_MIN_Y);
        glitch_evidence.flagpole_glitch_kind = None;
        glitch_evidence.flagpole_glitch_kind_confirmed = false;
        glitch_evidence.post_contact_outcome =
            Smb1FlagpolePostContactOutcome::HighContactNoWalkBounded;
        glitch_evidence.post_contact_verification_complete = true;
        let mut different_contact_style = maru.clone();
        different_contact_style.finish_variant =
            Some(Smb1FinishVariant::UnclassifiedFlagpoleContact);
        different_contact_style.finish_evidence = Some(glitch_evidence);
        different_contact_style.endpoint_frame = Some(499);
        different_contact_style.frames_from_level_start_to_endpoint = Some(399);
        let comparison = super::compare_smb1_timings(maru.clone(), different_contact_style)
            .expect("classified transition comparison");
        assert!(!comparison.evidence.finish_variant_match);
        assert!(!comparison.evidence.flagpole_glitch_kind_classified);
        assert_eq!(comparison.happylee_minus_maru_frames, Some(-1));
        assert!(comparison.comparable);
        assert!(comparison.complete);

        let mut contact_boundary = maru;
        contact_boundary.result_boundary = super::Smb1ResultBoundary::FlagContact;
        let mut transition_boundary = contact_boundary.clone();
        transition_boundary.result_boundary = super::Smb1ResultBoundary::CourseTransition;
        let comparison = super::compare_smb1_timings(contact_boundary, transition_boundary)
            .expect("mismatched-boundary comparison");
        assert!(!comparison.comparable);
        assert!(comparison
            .comparison_warning
            .expect("boundary warning")
            .contains("result boundaries differ"));
    }

    #[test]
    fn exit_phase_evidence_records_first_observation_of_each_task() {
        let mut machine = test_machine();
        let state = Smb1FrameState::from_machine(&machine);
        let mut measurement = super::Smb1Measurement::new(
            &machine,
            Some(Smb1LevelIdentity { world: 3, area: 0 }),
            0,
            super::Smb1ResultBoundary::CourseTransition,
        );
        measurement.flag_touch_milestone = Some(test_milestone(100));

        for (task, frame) in [(1, 101), (2, 102), (3, 103), (4, 104), (5, 105), (2, 106)] {
            machine.write_cpu(super::STAR_FLAG_TASK_CONTROL, task);
            measurement.observe_exit_phase(&machine, test_milestone(frame), state, state);
        }

        let evidence = measurement.exit_phase_evidence;
        assert_eq!(evidence.task1.expect("task 1").milestone.frame, 101);
        assert_eq!(evidence.task2.expect("task 2").milestone.frame, 102);
        assert_eq!(evidence.task3.expect("task 3").milestone.frame, 103);
        assert_eq!(evidence.task4.expect("task 4").milestone.frame, 104);
        assert_eq!(evidence.task5.expect("task 5").milestone.frame, 105);
    }

    #[test]
    fn transient_task1_and_persistent_task2_can_share_one_frame() {
        let mut machine = test_machine();
        let state = Smb1FrameState::from_machine(&machine);
        let mut measurement = super::Smb1Measurement::new(
            &machine,
            Some(Smb1LevelIdentity { world: 3, area: 0 }),
            0,
            super::Smb1ResultBoundary::CourseTransition,
        );
        measurement.flag_touch_milestone = Some(test_milestone(100));

        machine.write_cpu(super::STAR_FLAG_TASK_CONTROL, 1);
        measurement.observe_exit_phase(&machine, test_milestone(101), state, state);
        machine.write_cpu(super::STAR_FLAG_TASK_CONTROL, 2);
        measurement.observe_exit_phase(&machine, test_milestone(101), state, state);

        let evidence = measurement.exit_phase_evidence;
        assert_eq!(
            evidence.task1.expect("transient task 1").milestone.frame,
            101
        );
        assert_eq!(
            evidence.task2.expect("persistent task 2").milestone.frame,
            101
        );
    }

    #[test]
    fn exit_phase_snapshot_records_player_collision_gate() {
        let mut machine = test_machine();
        machine.write_cpu(super::PLAYER_COLLISION_BITS, 0x05);
        machine.write_cpu(super::STAR_FLAG_TASK_CONTROL, 1);
        let snapshot = super::smb1_exit_phase_snapshot(&machine, test_milestone(101));

        assert_eq!(snapshot.player_collision_bits, 0x05);

        let evidence = super::Smb1ExitPhaseEvidence {
            task1: Some(snapshot),
            ..super::Smb1ExitPhaseEvidence::default()
        };
        let json = serde_json::to_value(evidence).expect("exit evidence serializes");
        assert_eq!(json["task1"]["star_flag_task_control"], 1);
        assert_eq!(json["task1"]["player_collision_bits"], 0x05);
        assert!(json["task2"].is_null());
    }

    #[test]
    fn post_latch_snapshot_separates_contact_write_from_completed_frame() {
        let mut machine = test_machine();
        machine.write_cpu(super::FLAGPOLE_COLLISION_Y, 0xa4);
        machine.write_cpu(super::PLAYER_Y, 0xa5);
        machine.write_cpu(super::PLAYER_Y_MOVE_FORCE, 0x37);
        machine.write_cpu(super::PLAYER_Y_SPEED, 0xfd);
        machine.write_cpu(super::PLAYER_COLLISION_BITS, 0x05);
        machine.write_cpu(super::GAME_ENGINE_SUBROUTINE, 5);
        machine.write_cpu(super::STAR_FLAG_TASK_CONTROL, 2);
        let contact = test_milestone(100);
        let completed = test_milestone(101);

        let snapshot = super::smb1_post_latch_snapshot(&machine, contact, completed);

        assert_eq!(snapshot.contact_write.frame, 100);
        assert_eq!(snapshot.completed_frame.frame, 101);
        assert_eq!(snapshot.flagpole_collision_y, 0xa4);
        assert_eq!(snapshot.player_y, 0xa5);
        assert_eq!(snapshot.player_y_move_force, 0x37);
        assert_eq!(snapshot.player_y_speed, 0xfd);
        assert_eq!(snapshot.player_collision_bits, 0x05);
        assert_eq!(snapshot.engine_subroutine, 5);
        assert_eq!(snapshot.star_flag_task_control, 2);
    }

    #[test]
    fn completed_contact_frame_requires_a_write_and_keeps_the_first_boundary() {
        let mut machine = test_machine();
        machine.write_cpu(super::FLAGPOLE_COLLISION_Y, 0xa4);
        machine.write_cpu(super::PLAYER_Y, 0xa4);
        let target = Some(Smb1LevelIdentity { world: 3, area: 0 });
        let mut measurement = super::Smb1Measurement::new(
            &machine,
            target,
            0,
            super::Smb1ResultBoundary::CourseTransition,
        );
        let (mut fallback_evidence, _) = glitch_contact_evidence(0xa4);
        fallback_evidence.contact_write_observed = false;
        measurement.finish_evidence = Some(fallback_evidence);
        measurement.flag_touch_milestone = Some(test_milestone(100));

        measurement.record_boundary(&machine);
        assert!(measurement
            .exit_phase_evidence
            .completed_contact_frame
            .is_none());

        measurement
            .finish_evidence
            .as_mut()
            .expect("finish evidence")
            .contact_write_observed = true;
        measurement.record_boundary(&machine);
        let first = measurement
            .exit_phase_evidence
            .completed_contact_frame
            .expect("instruction-backed contact boundary");
        assert_eq!(first.player_y, 0xa4);

        machine.write_cpu(super::PLAYER_Y, 0xa5);
        machine.state.ppu.frame = machine.state.ppu.frame.saturating_add(1);
        measurement.record_boundary(&machine);
        assert_eq!(
            measurement
                .exit_phase_evidence
                .completed_contact_frame
                .expect("first boundary retained"),
            first
        );
    }

    #[test]
    fn exit_phase_evidence_leaves_skipped_tasks_empty() {
        let mut machine = test_machine();
        let state = Smb1FrameState::from_machine(&machine);
        let mut measurement = super::Smb1Measurement::new(
            &machine,
            Some(Smb1LevelIdentity { world: 3, area: 0 }),
            0,
            super::Smb1ResultBoundary::CourseTransition,
        );
        measurement.flag_touch_milestone = Some(test_milestone(100));
        machine.write_cpu(super::STAR_FLAG_TASK_CONTROL, 4);
        measurement.observe_exit_phase(&machine, test_milestone(104), state, state);

        assert!(measurement.exit_phase_evidence.task1.is_none());
        assert!(measurement.exit_phase_evidence.task2.is_none());
        assert!(measurement.exit_phase_evidence.task3.is_none());
        assert_eq!(
            measurement
                .exit_phase_evidence
                .task4
                .expect("task 4")
                .milestone
                .frame,
            104
        );
    }

    #[test]
    fn expected_next_course_requires_same_world_and_one_level_increment() {
        let source = super::Smb1CourseIdentity {
            world: 7,
            level: 1,
            area: 1,
            area_type: 1,
        };
        assert!(super::is_expected_next_course(
            source,
            super::Smb1CourseIdentity { level: 2, ..source }
        ));
        assert!(!super::is_expected_next_course(source, source));
        assert!(!super::is_expected_next_course(
            source,
            super::Smb1CourseIdentity {
                world: 6,
                level: 2,
                ..source
            }
        ));
        assert!(!super::is_expected_next_course(
            source,
            super::Smb1CourseIdentity { level: 3, ..source }
        ));
    }

    #[test]
    fn post_contact_transition_rejects_death_game_over_and_restart() {
        let previous = Smb1FrameState {
            operation_mode: 1,
            operation_task: 3,
            engine_subroutine: 5,
            number_of_lives: 2,
            ..Default::default()
        };
        assert!(super::post_contact_transition_invalidated(
            previous,
            Smb1FrameState {
                engine_subroutine: 11,
                ..previous
            }
        ));
        assert!(super::post_contact_transition_invalidated(
            previous,
            Smb1FrameState {
                number_of_lives: 1,
                ..previous
            }
        ));
        assert!(super::post_contact_transition_invalidated(
            previous,
            Smb1FrameState {
                operation_mode: super::GAME_OVER_MODE,
                ..previous
            }
        ));
        assert!(super::post_contact_transition_invalidated(
            previous,
            Smb1FrameState {
                engine_subroutine: 7,
                ..previous
            }
        ));
        assert!(!super::post_contact_transition_invalidated(
            previous, previous
        ));
    }

    #[test]
    fn comparison_rejects_mismatched_frame_phases() {
        let mut phase_different = test_timing_report(
            Some(Smb1LevelIdentity { world: 3, area: 0 }),
            "strict-no-contradictory-directions",
            FrameDriverConfig::default().phase_summary(),
        );
        phase_different.frame_phase = FrameDriverConfig::after_boundary(20, 0)
            .expect("valid phase")
            .phase_summary();
        let comparison = super::compare_smb1_timings(
            test_timing_report(
                Some(Smb1LevelIdentity { world: 3, area: 0 }),
                "strict-no-contradictory-directions",
                FrameDriverConfig::default().phase_summary(),
            ),
            phase_different,
        )
        .expect("phase comparison");
        assert!(!comparison.evidence.frame_phase_match);
        assert!(!comparison.comparable);
        assert!(!comparison.complete);
        assert!(comparison
            .comparison_warning
            .expect("phase warning")
            .contains("frame handoff phases differ"));
    }

    #[test]
    fn comparison_rejects_mismatched_timing_profiles() {
        let maru = test_timing_report(
            Some(Smb1LevelIdentity { world: 3, area: 0 }),
            "strict-no-contradictory-directions",
            FrameDriverConfig::default().phase_summary(),
        );
        let mut happylee = maru.clone();
        happylee.profile_version = SMB1_TIMING_PROFILE_VERSION.saturating_sub(1);

        let comparison = super::compare_smb1_timings(maru, happylee).expect("profile comparison");
        assert!(!comparison.evidence.timing_profile_version_match);
        assert!(!comparison.comparable);
        assert!(!comparison.complete);
        assert!(comparison
            .comparison_warning
            .expect("profile warning")
            .contains("timing profile revisions differ"));
    }

    #[test]
    fn comparison_reports_sub_rule_gain_without_claiming_effective_gain() {
        let report = |raw_frames: u64, finish_phase: u8| -> Smb1TimingReport {
            let mut report = Smb1TimingReport {
                schema: "nes-smb1-timing",
                profile_version: SMB1_TIMING_PROFILE_VERSION,
                rom_sha256: "rom".to_string(),
                source_sha256: "source".to_string(),
                initial_state_provenance: super::Smb1InitialStateProvenance::clean_reset(None),
                validation_scope: "clean-reset-full-replay",
                checkpoint: None,
                input_frames: 17_882,
                executed_frames: 17_882,
                evaluation_bound_frame: None,
                termination_reason: "finish_observed",
                legality_mode: "strict-no-contradictory-directions".to_string(),
                frame_phase: FrameDriverConfig::default().phase_summary(),
                target_level: Some(Smb1LevelIdentity { world: 3, area: 0 }),
                endpoint_profile: super::Smb1EndpointProfile::Flagpole,
                result_boundary: super::Smb1ResultBoundary::FlagContact,
                level_start_frame: Some(100),
                endpoint_frame: Some(100 + raw_frames),
                flag_touch_frame: Some(100 + raw_frames),
                frames_from_level_start_to_flag: Some(raw_frames),
                frames_from_level_start_to_endpoint: Some(raw_frames),
                frame_rule_timing: None,
                level_start_milestone: None,
                flag_touch_milestone: None,
                endpoint_milestone: None,
                finish_variant: Some(Smb1FinishVariant::FlagpoleGlitch),
                finish_evidence: None,
                exit_phase_evidence: None,
                endpoint_object_evidence: None,
                fish_interactions: Smb1FishInteractionSummary::default(),
                cpu_cycles_from_level_start_to_flag: None,
                ppu_dots_from_level_start_to_flag: None,
                cpu_cycles_from_level_start_to_endpoint: None,
                ppu_dots_from_level_start_to_endpoint: None,
                level_start_state: None,
                flag_touch_state: None,
                endpoint_state: None,
                final_state: Smb1FrameState::default(),
                engine_subroutines_seen: Vec::new(),
                routine_transitions: Vec::new(),
                sampled_states: Vec::new(),
                start_trigger: "start",
                finish_trigger: "finish",
            };
            report.frame_rule_timing = SMB1_FRAME_RULE_CONFIG.evaluate(raw_frames, 2, finish_phase);
            report
        };
        let maru = report(1_000, 10);
        let candidate = report(999, 11);
        let comparison = super::compare_smb1_timings(maru, candidate).expect("comparison");
        assert_eq!(comparison.happylee_minus_maru_frames, Some(-1));
        assert_eq!(comparison.happylee_minus_maru_rule_adjusted_frames, Some(0));
        assert_eq!(comparison.happylee_minus_maru_rule_slots, Some(0));
        assert!(comparison.evidence.frame_rule_config_match);
        assert!(comparison.complete);
    }

    #[test]
    fn final_victory_comparison_uses_raw_endpoint_without_frame_rule() {
        let final_report = |raw_frames: u64| {
            let mut report = test_timing_report(
                Some(Smb1LevelIdentity {
                    world: super::FINAL_WORLD_NUMBER,
                    area: 3,
                }),
                "strict-no-contradictory-directions",
                FrameDriverConfig::default().phase_summary(),
            );
            report.endpoint_profile = super::Smb1EndpointProfile::FinalVictory;
            report.endpoint_frame = Some(100 + raw_frames);
            report.flag_touch_frame = None;
            report.frames_from_level_start_to_flag = None;
            report.frames_from_level_start_to_endpoint = Some(raw_frames);
            report.finish_variant = Some(Smb1FinishVariant::FinalVictory);
            report.cpu_cycles_from_level_start_to_flag = None;
            report.ppu_dots_from_level_start_to_flag = None;
            report.cpu_cycles_from_level_start_to_endpoint = Some(raw_frames * 3);
            report.ppu_dots_from_level_start_to_endpoint = Some(raw_frames * 9);
            report.finish_trigger = "final victory";
            report
        };

        let comparison = super::compare_smb1_timings(final_report(2659), final_report(2660))
            .expect("final-victory comparison");
        assert!(comparison.complete);
        assert!(comparison.comparable);
        assert_eq!(comparison.happylee_minus_maru_frames, Some(1));
        assert_eq!(comparison.happylee_minus_maru_cpu_cycles, Some(3));
        assert_eq!(comparison.happylee_minus_maru_ppu_dots, Some(9));
        assert_eq!(comparison.happylee_minus_maru_rule_adjusted_frames, None);
        assert_eq!(comparison.happylee_minus_maru_rule_slots, None);

        let mut flagpole = final_report(2660);
        flagpole.endpoint_profile = super::Smb1EndpointProfile::Flagpole;
        flagpole.finish_variant = Some(Smb1FinishVariant::FlagpoleGlitch);
        flagpole.flag_touch_frame = flagpole.endpoint_frame;
        flagpole.frames_from_level_start_to_flag = flagpole.frames_from_level_start_to_endpoint;
        let mixed = super::compare_smb1_timings(final_report(2659), flagpole)
            .expect("mixed endpoint comparison");
        assert!(!mixed.complete);
        assert!(!mixed.comparable);
        assert!(mixed
            .comparison_warning
            .expect("endpoint mismatch warning")
            .contains("endpoint profiles differ"));
    }
}
