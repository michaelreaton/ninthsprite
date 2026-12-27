//! Deterministic adaptive scheduling of SMB1 branch windows.
//!
//! The scheduler ranks bounded baseline trace samples using internal state
//! evidence only. It never changes the emulator, input palette, or promotion
//! gate; it only chooses which already-supported window frames to evaluate.

use std::fmt;

use serde::{ser::SerializeStruct, Serialize, Serializer};

use crate::smb1::{Smb1HotspotSignature, Smb1WaypointProfile, SMB1_FRAME_RULE_CONFIG};
use crate::smb1_trace::Smb1TraceSample;

/// Maximum adaptive windows accepted by the scheduler.
pub const MAX_SMB1_SCHEDULE_WINDOWS: usize = 64;

/// Maximum separation accepted between adjacent candidate windows.
pub const MAX_SMB1_SCHEDULE_SEPARATION: usize = 1_024;

const FISH_ACTIVE_SCORE: u32 = 4_000;
const FISH_MOTION_SCORE: u32 = 2_500;
const FISH_COLLISION_SCORE: u32 = 12_000;
const FISH_STOMP_SCORE: u32 = 18_000;
const OBJECT_TOPOLOGY_SCORE: u32 = 1_500;
const FRAME_RULE_BOUNDARY_SCORE: u32 = 600;
const WAYPOINT_SCORE: u32 = 500;
const MOTION_TRANSITION_SCORE: u32 = 100;

/// Window selection policy exposed by the SMB1 sweep report.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Smb1WindowPolicy {
    /// Preserve the existing fixed-stride sweep order.
    Linear,
    /// Rank baseline internal-state hotspots before evaluating windows.
    AdaptiveHotspot,
}

impl Smb1WindowPolicy {
    /// Stable command/report spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::AdaptiveHotspot => "adaptive-hotspot",
        }
    }
}

/// Machine-readable reasons a scheduled frame received priority.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Smb1HotspotFlags {
    bits: u8,
}

impl Smb1HotspotFlags {
    const FLYING_FISH_ACTIVE: u8 = 1 << 0;
    const FLYING_FISH_MOTION_CHANGED: u8 = 1 << 1;
    const FLYING_FISH_COLLISION: u8 = 1 << 2;
    const FLYING_FISH_STOMP: u8 = 1 << 3;
    const OBJECT_TOPOLOGY_CHANGED: u8 = 1 << 4;
    const FRAME_RULE_BOUNDARY: u8 = 1 << 5;
    const WAYPOINT_MATCHED: u8 = 1 << 6;
    const MOTION_TRANSITION: u8 = 1 << 7;

    fn from_values(values: [bool; 8]) -> Self {
        let masks = [
            Self::FLYING_FISH_ACTIVE,
            Self::FLYING_FISH_MOTION_CHANGED,
            Self::FLYING_FISH_COLLISION,
            Self::FLYING_FISH_STOMP,
            Self::OBJECT_TOPOLOGY_CHANGED,
            Self::FRAME_RULE_BOUNDARY,
            Self::WAYPOINT_MATCHED,
            Self::MOTION_TRANSITION,
        ];
        let mut bits = 0;
        for (value, mask) in values.into_iter().zip(masks) {
            if value {
                bits |= mask;
            }
        }
        Self { bits }
    }

    const fn contains(self, mask: u8) -> bool {
        self.bits & mask != 0
    }

    /// Whether an active flying fish is present in the fixed object table.
    #[must_use]
    pub const fn flying_fish_active(self) -> bool {
        self.contains(Self::FLYING_FISH_ACTIVE)
    }

    /// Whether fish slot or signed motion changed from the preceding sample.
    #[must_use]
    pub const fn flying_fish_motion_changed(self) -> bool {
        self.contains(Self::FLYING_FISH_MOTION_CHANGED)
    }

    /// Whether the ROM's per-slot collision latch rose for a flying fish.
    #[must_use]
    pub const fn flying_fish_collision(self) -> bool {
        self.contains(Self::FLYING_FISH_COLLISION)
    }

    /// Whether a flying fish collision also produced the ROM's stomp state.
    #[must_use]
    pub const fn flying_fish_stomp(self) -> bool {
        self.contains(Self::FLYING_FISH_STOMP)
    }

    /// Whether active enemy-slot topology changed from the preceding sample.
    #[must_use]
    pub const fn object_topology_changed(self) -> bool {
        self.contains(Self::OBJECT_TOPOLOGY_CHANGED)
    }

    /// Whether the frame-rule timer is at or crossing a boundary.
    #[must_use]
    pub const fn frame_rule_boundary(self) -> bool {
        self.contains(Self::FRAME_RULE_BOUNDARY)
    }

    /// Whether the configured internal waypoint matched at this sample.
    #[must_use]
    pub const fn waypoint_matched(self) -> bool {
        self.contains(Self::WAYPOINT_MATCHED)
    }

    /// Whether player/routine motion changed from the preceding sample.
    #[must_use]
    pub const fn motion_transition(self) -> bool {
        self.contains(Self::MOTION_TRANSITION)
    }
}

impl Serialize for Smb1HotspotFlags {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut fields = serializer.serialize_struct("Smb1HotspotFlags", 8)?;
        fields.serialize_field("flying_fish_active", &self.flying_fish_active())?;
        fields.serialize_field(
            "flying_fish_motion_changed",
            &self.flying_fish_motion_changed(),
        )?;
        fields.serialize_field("flying_fish_collision", &self.flying_fish_collision())?;
        fields.serialize_field("flying_fish_stomp", &self.flying_fish_stomp())?;
        fields.serialize_field("object_topology_changed", &self.object_topology_changed())?;
        fields.serialize_field("frame_rule_boundary", &self.frame_rule_boundary())?;
        fields.serialize_field("waypoint_matched", &self.waypoint_matched())?;
        fields.serialize_field("motion_transition", &self.motion_transition())?;
        fields.end()
    }
}

/// One selected adaptive branch window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Smb1ScheduledWindow {
    /// Absolute PPU frame at which the replacement window begins.
    pub branch_frame: usize,
    /// Rank among all eligible candidates before the window cap is applied.
    pub priority_rank: usize,
    /// Deterministic integer hotspot score.
    pub priority_score: u32,
    /// Internal reasons contributing to the score.
    pub hotspot_flags: Smb1HotspotFlags,
    /// SMB1 frame-rule phase at this frame.
    pub frame_rule_phase: u8,
    /// Coarse 21-frame coverage bucket.
    pub coverage_bucket: usize,
    /// Fixed-width internal route signature at the branch frame.
    pub hotspot_signature: Smb1HotspotSignature,
}

/// Errors returned when an adaptive schedule cannot be formed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Smb1ScheduleError {
    /// The requested inclusive range is invalid.
    InvalidRange {
        /// First requested frame.
        start_frame: usize,
        /// Last requested frame.
        end_frame: usize,
    },
    /// A stride of zero would not advance the candidate scan.
    ZeroStride,
    /// No windows may be requested.
    ZeroWindowCount,
    /// The configured window count exceeds the hard bound.
    WindowCountTooLarge {
        /// Requested maximum window count.
        requested: usize,
        /// Hard scheduler maximum.
        maximum: usize,
    },
    /// A zero separation would disable the scheduler's spacing invariant.
    ZeroSeparation,
    /// The separation exceeds the hard bound.
    SeparationTooLarge {
        /// Requested minimum separation.
        requested: usize,
        /// Hard scheduler maximum separation.
        maximum: usize,
    },
    /// The trace did not contain a sample at the protected start frame.
    MissingStartSample {
        /// Protected branch frame that was not sampled.
        start_frame: usize,
    },
    /// The trace was larger than the scheduler's bounded input contract.
    TraceTooLarge {
        /// Number of supplied samples.
        samples: usize,
        /// Maximum accepted samples.
        maximum: usize,
    },
}

impl fmt::Display for Smb1ScheduleError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRange {
                start_frame,
                end_frame,
            } => write!(
                formatter,
                "adaptive schedule start frame {start_frame} is after end frame {end_frame}"
            ),
            Self::ZeroStride => write!(
                formatter,
                "adaptive schedule stride must be greater than zero"
            ),
            Self::ZeroWindowCount => write!(
                formatter,
                "adaptive schedule window count must be greater than zero"
            ),
            Self::WindowCountTooLarge { requested, maximum } => write!(
                formatter,
                "adaptive schedule requests {requested} windows; maximum is {maximum}"
            ),
            Self::ZeroSeparation => write!(
                formatter,
                "adaptive schedule minimum separation must be greater than zero"
            ),
            Self::SeparationTooLarge { requested, maximum } => write!(
                formatter,
                "adaptive schedule minimum separation {requested} exceeds maximum {maximum}"
            ),
            Self::MissingStartSample { start_frame } => write!(
                formatter,
                "adaptive schedule trace has no protected start sample at frame {start_frame}"
            ),
            Self::TraceTooLarge { samples, maximum } => write!(
                formatter,
                "adaptive schedule received {samples} trace samples; maximum is {maximum}"
            ),
        }
    }
}

impl std::error::Error for Smb1ScheduleError {}

#[derive(Debug, Clone, Copy)]
struct ScoredWindow {
    branch_frame: usize,
    priority_score: u32,
    hotspot_flags: Smb1HotspotFlags,
    frame_rule_phase: u8,
    coverage_bucket: usize,
    hotspot_signature: Smb1HotspotSignature,
    priority_rank: usize,
}

/// Rank a bounded trace and return deterministic adaptive branch windows.
///
/// The protected start frame is always selected when present. Selection first
/// fills distinct frame-rule phases up to the configured budget, then fills
/// remaining capacity by hotspot score. The final list is sorted by absolute
/// frame so callers can reuse one forward-only emulator checkpoint cursor.
pub fn schedule_smb1_windows(
    samples: &[Smb1TraceSample],
    start_frame: usize,
    end_frame: usize,
    stride: usize,
    max_windows: usize,
    min_window_separation: usize,
    waypoint: Option<Smb1WaypointProfile>,
) -> Result<Vec<Smb1ScheduledWindow>, Smb1ScheduleError> {
    validate_schedule_inputs(
        samples,
        start_frame,
        end_frame,
        stride,
        max_windows,
        min_window_separation,
    )?;
    let candidates = rank_scored_windows(collect_scored_windows(
        samples,
        start_frame,
        end_frame,
        stride,
        waypoint,
    )?);
    let selected =
        select_scored_windows(&candidates, start_frame, max_windows, min_window_separation);
    Ok(selected
        .into_iter()
        .map(|candidate| Smb1ScheduledWindow {
            branch_frame: candidate.branch_frame,
            priority_rank: candidate.priority_rank,
            priority_score: candidate.priority_score,
            hotspot_flags: candidate.hotspot_flags,
            frame_rule_phase: candidate.frame_rule_phase,
            coverage_bucket: candidate.coverage_bucket,
            hotspot_signature: candidate.hotspot_signature,
        })
        .collect())
}

fn validate_schedule_inputs(
    samples: &[Smb1TraceSample],
    start_frame: usize,
    end_frame: usize,
    stride: usize,
    max_windows: usize,
    min_window_separation: usize,
) -> Result<(), Smb1ScheduleError> {
    if start_frame > end_frame {
        return Err(Smb1ScheduleError::InvalidRange {
            start_frame,
            end_frame,
        });
    }
    if stride == 0 {
        return Err(Smb1ScheduleError::ZeroStride);
    }
    if max_windows == 0 {
        return Err(Smb1ScheduleError::ZeroWindowCount);
    }
    if max_windows > MAX_SMB1_SCHEDULE_WINDOWS {
        return Err(Smb1ScheduleError::WindowCountTooLarge {
            requested: max_windows,
            maximum: MAX_SMB1_SCHEDULE_WINDOWS,
        });
    }
    if min_window_separation == 0 {
        return Err(Smb1ScheduleError::ZeroSeparation);
    }
    if min_window_separation > MAX_SMB1_SCHEDULE_SEPARATION {
        return Err(Smb1ScheduleError::SeparationTooLarge {
            requested: min_window_separation,
            maximum: MAX_SMB1_SCHEDULE_SEPARATION,
        });
    }
    if samples.len() > crate::smb1_trace::MAX_SMB1_TRACE_FRAMES {
        return Err(Smb1ScheduleError::TraceTooLarge {
            samples: samples.len(),
            maximum: crate::smb1_trace::MAX_SMB1_TRACE_FRAMES,
        });
    }
    Ok(())
}

fn collect_scored_windows(
    samples: &[Smb1TraceSample],
    start_frame: usize,
    end_frame: usize,
    stride: usize,
    waypoint: Option<Smb1WaypointProfile>,
) -> Result<Vec<ScoredWindow>, Smb1ScheduleError> {
    let mut candidates = Vec::with_capacity(samples.len().min(MAX_SMB1_SCHEDULE_WINDOWS * 32));
    let mut previous = None;
    let mut has_start = false;
    for sample in samples.iter().copied() {
        let Ok(frame) = usize::try_from(sample.absolute_frame) else {
            continue;
        };
        if frame < start_frame {
            continue;
        }
        if frame > end_frame {
            break;
        }
        let scored = score_sample(sample, previous, waypoint);
        has_start |= frame == start_frame;
        if frame == start_frame || (frame - start_frame) % stride == 0 {
            candidates.push(scored);
        }
        previous = Some(sample);
    }
    if has_start {
        Ok(candidates)
    } else {
        Err(Smb1ScheduleError::MissingStartSample { start_frame })
    }
}

fn rank_scored_windows(mut candidates: Vec<ScoredWindow>) -> Vec<ScoredWindow> {
    candidates.sort_by(|left, right| {
        right
            .priority_score
            .cmp(&left.priority_score)
            .then_with(|| left.branch_frame.cmp(&right.branch_frame))
    });
    for (index, candidate) in candidates.iter_mut().enumerate() {
        candidate.priority_rank = index.saturating_add(1);
    }
    candidates
}

fn select_scored_windows(
    candidates: &[ScoredWindow],
    start_frame: usize,
    max_windows: usize,
    min_window_separation: usize,
) -> Vec<ScoredWindow> {
    let phase_floor = max_windows.min(distinct_phase_count(candidates));
    let mut selected = Vec::with_capacity(max_windows.min(candidates.len()));
    let mut selected_phases = [false; 21];

    if let Some(start) = candidates
        .iter()
        .find(|candidate| candidate.branch_frame == start_frame)
        .copied()
    {
        mark_phase(&mut selected_phases, start.frame_rule_phase);
        selected.push(start);
    }
    for candidate in candidates {
        if selected.len() >= phase_floor {
            break;
        }
        if selected_phases[phase_index(candidate.frame_rule_phase)]
            || !separated(candidate, &selected, min_window_separation)
        {
            continue;
        }
        mark_phase(&mut selected_phases, candidate.frame_rule_phase);
        selected.push(*candidate);
    }
    for candidate in candidates {
        if selected.len() >= max_windows {
            break;
        }
        if selected
            .iter()
            .any(|selected| selected.branch_frame == candidate.branch_frame)
            || !separated(candidate, &selected, min_window_separation)
        {
            continue;
        }
        selected.push(*candidate);
    }
    selected.sort_by_key(|candidate| candidate.branch_frame);
    selected
}

/// Return the sorted unique frame-rule phases represented by a schedule.
#[must_use]
pub fn scheduled_frame_rule_phases(windows: &[Smb1ScheduledWindow]) -> Vec<u8> {
    let mut phases = windows
        .iter()
        .map(|window| window.frame_rule_phase)
        .collect::<Vec<_>>();
    phases.sort_unstable();
    phases.dedup();
    phases
}

fn score_sample(
    sample: Smb1TraceSample,
    previous: Option<Smb1TraceSample>,
    waypoint: Option<Smb1WaypointProfile>,
) -> ScoredWindow {
    let objects = sample.object_evidence;
    let previous_objects = previous.map(|sample| sample.object_evidence);
    let previous_signature = previous.map(|sample| sample.hotspot_signature);
    let flags = Smb1HotspotFlags::from_values([
        objects.has_flying_cheep_cheep(),
        previous_signature.is_some_and(|previous| {
            previous.flying_cheep_cheep_mask != sample.hotspot_signature.flying_cheep_cheep_mask
                || previous.flying_cheep_cheep_negative_y_speed_mask
                    != sample
                        .hotspot_signature
                        .flying_cheep_cheep_negative_y_speed_mask
                || previous.flying_cheep_cheep_relative_x_bucket
                    != sample
                        .hotspot_signature
                        .flying_cheep_cheep_relative_x_bucket
                || previous.flying_cheep_cheep_relative_y_bucket
                    != sample
                        .hotspot_signature
                        .flying_cheep_cheep_relative_y_bucket
        }),
        sample.fish_hit_evidence.collision_observed(),
        sample.fish_hit_evidence.stomp_observed(),
        previous_objects.is_some_and(|previous| {
            previous.active_enemy_mask != objects.active_enemy_mask
                || previous.flying_cheep_cheep_mask != objects.flying_cheep_cheep_mask
        }),
        sample.state.frame_rule <= 1
            || previous.is_some_and(|previous| previous.state.frame_rule > sample.state.frame_rule),
        waypoint.is_some_and(|waypoint| {
            waypoint.matches_with_area_pointer(sample.state, objects, Some(sample.area_pointer))
        }),
        previous.is_some_and(|previous| {
            previous.state.player_x_speed != sample.state.player_x_speed
                || previous.state.player_y_speed != sample.state.player_y_speed
                || previous.state.engine_subroutine != sample.state.engine_subroutine
                || previous.state.player_state != sample.state.player_state
        }),
    ]);
    let mut priority_score = 0_u32;
    priority_score += u32::from(flags.flying_fish_active()) * FISH_ACTIVE_SCORE;
    priority_score += u32::from(flags.flying_fish_motion_changed()) * FISH_MOTION_SCORE;
    priority_score += u32::from(flags.flying_fish_collision()) * FISH_COLLISION_SCORE;
    priority_score += u32::from(flags.flying_fish_stomp()) * FISH_STOMP_SCORE;
    priority_score += u32::from(flags.object_topology_changed()) * OBJECT_TOPOLOGY_SCORE;
    priority_score += u32::from(flags.frame_rule_boundary()) * FRAME_RULE_BOUNDARY_SCORE;
    priority_score += u32::from(flags.waypoint_matched()) * WAYPOINT_SCORE;
    priority_score += u32::from(flags.motion_transition()) * MOTION_TRANSITION_SCORE;
    ScoredWindow {
        branch_frame: usize::try_from(sample.absolute_frame).unwrap_or(usize::MAX),
        priority_score,
        hotspot_flags: flags,
        frame_rule_phase: sample.state.frame_rule,
        coverage_bucket: usize::try_from(sample.absolute_frame).unwrap_or(usize::MAX)
            / usize::from(SMB1_FRAME_RULE_CONFIG.period),
        hotspot_signature: sample.hotspot_signature,
        priority_rank: 0,
    }
}

fn distinct_phase_count(candidates: &[ScoredWindow]) -> usize {
    let mut phases = [false; 21];
    for candidate in candidates {
        mark_phase(&mut phases, candidate.frame_rule_phase);
    }
    phases.into_iter().filter(|present| *present).count()
}

fn phase_index(phase: u8) -> usize {
    usize::from(phase) % 21
}

fn mark_phase(phases: &mut [bool; 21], phase: u8) {
    phases[phase_index(phase)] = true;
}

fn separated(candidate: &ScoredWindow, selected: &[ScoredWindow], minimum: usize) -> bool {
    selected
        .iter()
        .all(|other| candidate.branch_frame.abs_diff(other.branch_frame) >= minimum)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::smb1::{Smb1FrameState, Smb1ObjectEvidence};

    fn sample(frame: usize, phase: u8, fish: bool, active_mask: u8) -> Smb1TraceSample {
        let mut state = Smb1FrameState {
            frame: frame as u64,
            frame_rule: phase,
            world_number: 3,
            area_number: 0,
            operation_mode: 1,
            operation_task: 3,
            ..Smb1FrameState::default()
        };
        state.player_x_speed = u8::try_from(frame).unwrap_or_default();
        let mut objects = Smb1ObjectEvidence {
            active_enemy_mask: active_mask,
            ..Smb1ObjectEvidence::default()
        };
        if fish {
            objects.flying_cheep_cheep_mask = 1;
            objects.enemy_slots[0].active = true;
            objects.enemy_slots[0].id = crate::smb1::FLYING_CHEEP_CHEEP_ID;
        }
        Smb1TraceSample {
            absolute_frame: frame as u64,
            source_frame: Some(frame),
            input: None,
            state,
            area_pointer: 0,
            screen_geometry: crate::smb1_trace::Smb1ScreenGeometryEvidence::default(),
            player_coordinate_writes: crate::smb1_trace::Smb1PlayerCoordinateWriteEvidence::default(
            ),
            object_evidence: objects,
            fish_hit_evidence: crate::smb1::Smb1FishHitEvidence::default(),
            hotspot_signature: Smb1HotspotSignature {
                active_enemy_mask: active_mask,
                flying_cheep_cheep_mask: objects.flying_cheep_cheep_mask,
                ..Smb1HotspotSignature::default()
            },
            ram_fingerprint: 0,
            core_state_hash: 0,
        }
    }

    #[test]
    fn adaptive_selection_is_deterministic_and_protects_start() {
        let samples = (100..=160)
            .map(|frame| {
                sample(
                    frame,
                    u8::try_from(frame % 21).unwrap_or_default(),
                    frame % 10 == 0,
                    1,
                )
            })
            .collect::<Vec<_>>();
        let first = schedule_smb1_windows(&samples, 100, 160, 1, 8, 4, None).unwrap();
        let second = schedule_smb1_windows(&samples, 100, 160, 1, 8, 4, None).unwrap();
        assert_eq!(first, second);
        assert_eq!(first[0].branch_frame, 100);
        assert!(first.len() <= 8);
        assert!(first
            .windows(2)
            .all(|pair| pair[1].branch_frame - pair[0].branch_frame >= 4));
    }

    #[test]
    fn fish_activity_receives_hotspot_priority_and_flags() {
        let samples = vec![
            sample(100, 10, false, 0),
            sample(101, 11, true, 1),
            sample(102, 12, false, 1),
        ];
        let windows = schedule_smb1_windows(&samples, 100, 102, 1, 2, 1, None).unwrap();
        let fish = windows
            .iter()
            .find(|window| window.branch_frame == 101)
            .unwrap();
        assert!(fish.hotspot_flags.flying_fish_active());
        assert!(fish.hotspot_flags.flying_fish_motion_changed());
        assert!(fish.priority_score > windows[0].priority_score);
    }

    #[test]
    fn fish_collision_and_stomp_receive_priority_above_presence_only() {
        let previous = sample(100, 10, true, 1);
        let mut current = sample(101, 11, true, 1);
        current.fish_hit_evidence = crate::smb1::Smb1FishHitEvidence {
            collision_bit_rising_mask: 1,
            defeated_state_rising_mask: 1,
            stomp_mask: 1,
            ..Default::default()
        };
        let windows = schedule_smb1_windows(&[previous, current], 100, 101, 1, 2, 1, None).unwrap();
        let fish = windows
            .iter()
            .find(|window| window.branch_frame == 101)
            .unwrap();
        assert!(fish.hotspot_flags.flying_fish_collision());
        assert!(fish.hotspot_flags.flying_fish_stomp());
        assert!(fish.priority_score > 20_000);
    }

    #[test]
    fn phase_floor_retains_distinct_phases_when_budget_allows() {
        let samples = (200..=220)
            .map(|frame| {
                sample(
                    frame,
                    u8::try_from(frame - 200).unwrap_or_default(),
                    false,
                    0,
                )
            })
            .collect::<Vec<_>>();
        let windows = schedule_smb1_windows(&samples, 200, 220, 1, 5, 1, None).unwrap();
        assert_eq!(scheduled_frame_rule_phases(&windows).len(), 5);
    }

    #[test]
    fn invalid_scheduler_limits_fail_closed() {
        let samples = vec![sample(0, 0, false, 0)];
        assert!(matches!(
            schedule_smb1_windows(&samples, 1, 0, 1, 1, 1, None),
            Err(Smb1ScheduleError::InvalidRange { .. })
        ));
        assert!(matches!(
            schedule_smb1_windows(&samples, 0, 0, 0, 1, 1, None),
            Err(Smb1ScheduleError::ZeroStride)
        ));
        assert!(matches!(
            schedule_smb1_windows(&samples, 0, 0, 1, 1, 0, None),
            Err(Smb1ScheduleError::ZeroSeparation)
        ));
    }
}
