//! Exact-state synchronization support for repairing nonphysical SMB1 inputs.
//!
//! A permissive movie may be used as a timing/state reference, but a repair
//! succeeds only when physical-controller-legal replacement inputs reproduce
//! the complete mutable [`nes_core::NesState`] at a later frame boundary.
//! Hashes and weighted distances are ranking evidence only; neither can
//! promote a candidate to an exact synchronization match.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use nes_core::{ControllerButton, FrameInput, NesMachine};
use serde::Serialize;

use crate::smb1::Smb1FrameState;

/// Stable JSON schema identifier for a local SMB1 state-synchronization run.
pub const SMB1_STATE_SYNC_SCHEMA: &str = "nes-smb1-state-sync-search";

/// Current report version for [`SMB1_STATE_SYNC_SCHEMA`].
pub const SMB1_STATE_SYNC_SCHEMA_VERSION: u32 = 1;

/// Exact comparison result for one mutable emulator-state component.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Smb1StateSyncMatch {
    /// The complete component is equal.
    Match,
    /// At least one value in the component differs.
    Different,
}

impl From<bool> for Smb1StateSyncMatch {
    fn from(matches: bool) -> Self {
        if matches {
            Self::Match
        } else {
            Self::Different
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Smb1StateSyncMetrics {
    cpu_ram_differing_bytes: usize,
    cpu_ram_absolute_delta: u64,
    ppu_ram_differing_bytes: usize,
    prg_ram_differing_bytes: usize,
    chr_ram_differing_bytes: usize,
    cpu_state_match: Smb1StateSyncMatch,
    ppu_state_match: Smb1StateSyncMatch,
    apu_state_match: Smb1StateSyncMatch,
    mapper_state_match: Smb1StateSyncMatch,
    controller_state_match: Smb1StateSyncMatch,
    timing_state_match: Smb1StateSyncMatch,
    bus_and_dma_state_match: Smb1StateSyncMatch,
}

/// Exact and graded comparison between one candidate and reference state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Smb1StateSyncProgress {
    /// Whether the complete mutable emulator state is byte-for-byte equal.
    pub exact_state_match: bool,
    /// Search ranking score. Zero is reserved for exact state equality.
    pub score: u64,
    /// Diagnostic fingerprint of the candidate state.
    pub state_fingerprint: u64,
    /// Diagnostic fingerprint of the reference state.
    pub reference_state_fingerprint: u64,
    /// Differing bytes in SMB1's 2 KiB internal CPU RAM.
    pub cpu_ram_differing_bytes: usize,
    /// Sum of absolute byte deltas in internal CPU RAM.
    pub cpu_ram_absolute_delta: u64,
    /// Differing bytes in internal nametable RAM.
    pub ppu_ram_differing_bytes: usize,
    /// Differing bytes in cartridge PRG RAM.
    pub prg_ram_differing_bytes: usize,
    /// Differing bytes in cartridge CHR RAM.
    pub chr_ram_differing_bytes: usize,
    /// Differing fields in the compact typed SMB1 frame snapshot.
    pub typed_smb1_fields_differing: usize,
    /// Whether the complete CPU register/execution state matches.
    pub cpu_state_match: Smb1StateSyncMatch,
    /// Whether the complete PPU register/pipeline/local-memory state matches.
    pub ppu_state_match: Smb1StateSyncMatch,
    /// Whether the complete APU state matches.
    pub apu_state_match: Smb1StateSyncMatch,
    /// Whether the mutable mapper state matches.
    pub mapper_state_match: Smb1StateSyncMatch,
    /// Whether the controller latch/shift state matches.
    pub controller_state_match: Smb1StateSyncMatch,
    /// Whether the sub-cycle/frame timing state matches.
    pub timing_state_match: Smb1StateSyncMatch,
    /// Whether CPU open bus and OAM DMA state match.
    pub bus_and_dma_state_match: Smb1StateSyncMatch,
}

/// Compare a candidate to a same-frame reference.
///
/// The score provides a deterministic gradient for bounded search. Exact
/// acceptance always uses `NesState` equality and never a score threshold,
/// hash collision, typed subset, or framebuffer comparison.
#[must_use]
pub fn smb1_state_sync_progress(
    candidate: &NesMachine,
    reference: &NesMachine,
) -> Smb1StateSyncProgress {
    let exact_state_match = candidate.state == reference.state;
    let (cpu_ram_differing_bytes, cpu_ram_absolute_delta) =
        byte_difference(&candidate.state.ram, &reference.state.ram);
    let (ppu_ram_differing_bytes, _) =
        byte_difference(&candidate.state.ppu_ram, &reference.state.ppu_ram);
    let (prg_ram_differing_bytes, _) =
        byte_difference(&candidate.state.prg_ram, &reference.state.prg_ram);
    let (chr_ram_differing_bytes, _) =
        byte_difference(&candidate.state.chr_ram, &reference.state.chr_ram);
    let candidate_smb1 = Smb1FrameState::from_machine(candidate);
    let reference_smb1 = Smb1FrameState::from_machine(reference);
    let typed_smb1_fields_differing = typed_field_differences(candidate_smb1, reference_smb1);
    let metrics = Smb1StateSyncMetrics {
        cpu_ram_differing_bytes,
        cpu_ram_absolute_delta,
        ppu_ram_differing_bytes,
        prg_ram_differing_bytes,
        chr_ram_differing_bytes,
        cpu_state_match: (candidate.state.cpu == reference.state.cpu).into(),
        ppu_state_match: (candidate.state.ppu == reference.state.ppu).into(),
        apu_state_match: (candidate.state.apu == reference.state.apu).into(),
        mapper_state_match: (candidate.state.mapper == reference.state.mapper).into(),
        controller_state_match: (candidate.state.controller == reference.state.controller).into(),
        timing_state_match: (candidate.state.timing == reference.state.timing).into(),
        bus_and_dma_state_match: (candidate.state.cpu_open_bus == reference.state.cpu_open_bus
            && candidate.state.oam_dma_page == reference.state.oam_dma_page
            && candidate.state.oam_dma_index == reference.state.oam_dma_index
            && candidate.state.oam_dma_pending == reference.state.oam_dma_pending)
            .into(),
    };

    let score = if exact_state_match {
        0
    } else {
        synchronization_score(candidate_smb1, reference_smb1, metrics)
    };

    Smb1StateSyncProgress {
        exact_state_match,
        score,
        state_fingerprint: state_fingerprint(candidate),
        reference_state_fingerprint: state_fingerprint(reference),
        cpu_ram_differing_bytes,
        cpu_ram_absolute_delta,
        ppu_ram_differing_bytes,
        prg_ram_differing_bytes,
        chr_ram_differing_bytes,
        typed_smb1_fields_differing,
        cpu_state_match: metrics.cpu_state_match,
        ppu_state_match: metrics.ppu_state_match,
        apu_state_match: metrics.apu_state_match,
        mapper_state_match: metrics.mapper_state_match,
        controller_state_match: metrics.controller_state_match,
        timing_state_match: metrics.timing_state_match,
        bus_and_dma_state_match: metrics.bus_and_dma_state_match,
    }
}

/// Remove physically contradictory D-pad pairs while retaining all other
/// buttons. This supplies the deterministic no-change floor for a permissive
/// reference window; generated candidates remain independently validated.
#[must_use]
pub const fn legalize_smb1_reference_input(input: FrameInput) -> FrameInput {
    FrameInput::new(
        legalize_controller_mask(input.port1),
        legalize_controller_mask(input.port2),
    )
}

const fn legalize_controller_mask(mut buttons: u8) -> u8 {
    if buttons & ControllerButton::LEFT != 0 && buttons & ControllerButton::RIGHT != 0 {
        buttons &= !(ControllerButton::LEFT | ControllerButton::RIGHT);
    }
    if buttons & ControllerButton::UP != 0 && buttons & ControllerButton::DOWN != 0 {
        buttons &= !(ControllerButton::UP | ControllerButton::DOWN);
    }
    buttons
}

fn synchronization_score(
    candidate: Smb1FrameState,
    reference: Smb1FrameState,
    metrics: Smb1StateSyncMetrics,
) -> u64 {
    let mut score = 1_u64;
    add_mismatch(
        &mut score,
        candidate.world_number,
        reference.world_number,
        1_000_000_000_000_000,
    );
    add_mismatch(
        &mut score,
        candidate.level_number,
        reference.level_number,
        1_000_000_000_000_000,
    );
    add_mismatch(
        &mut score,
        candidate.area_number,
        reference.area_number,
        1_000_000_000_000_000,
    );
    add_mismatch(
        &mut score,
        candidate.area_type,
        reference.area_type,
        500_000_000_000_000,
    );
    add_mismatch(
        &mut score,
        candidate.operation_mode,
        reference.operation_mode,
        250_000_000_000_000,
    );
    add_mismatch(
        &mut score,
        candidate.operation_task,
        reference.operation_task,
        250_000_000_000_000,
    );
    add_mismatch(
        &mut score,
        candidate.engine_subroutine,
        reference.engine_subroutine,
        100_000_000_000_000,
    );
    add_mismatch(
        &mut score,
        candidate.player_state,
        reference.player_state,
        100_000_000_000_000,
    );

    score = score.saturating_add(
        u64::try_from(metrics.cpu_ram_differing_bytes)
            .unwrap_or(u64::MAX)
            .saturating_mul(1_000_000_000),
    );
    score = score.saturating_add(metrics.cpu_ram_absolute_delta.saturating_mul(1_000_000));

    let candidate_world_x = (u16::from(candidate.player_page) << 8) | u16::from(candidate.player_x);
    let reference_world_x = (u16::from(reference.player_page) << 8) | u16::from(reference.player_x);
    let candidate_world_y =
        (u16::from(candidate.player_y_high) << 8) | u16::from(candidate.player_y);
    let reference_world_y =
        (u16::from(reference.player_y_high) << 8) | u16::from(reference.player_y);
    score = score.saturating_add(
        u64::from(candidate_world_x.abs_diff(reference_world_x)).saturating_mul(250_000),
    );
    score = score.saturating_add(
        u64::from(candidate_world_y.abs_diff(reference_world_y)).saturating_mul(125_000),
    );
    score = score.saturating_add(
        u64::from(candidate.player_x_speed.abs_diff(reference.player_x_speed))
            .saturating_mul(50_000),
    );
    score = score.saturating_add(
        u64::from(candidate.player_y_speed.abs_diff(reference.player_y_speed))
            .saturating_mul(25_000),
    );

    let other_ram_differences = metrics
        .ppu_ram_differing_bytes
        .saturating_add(metrics.prg_ram_differing_bytes)
        .saturating_add(metrics.chr_ram_differing_bytes);
    score = score.saturating_add(
        u64::try_from(other_ram_differences)
            .unwrap_or(u64::MAX)
            .saturating_mul(10_000),
    );
    score = score.saturating_add(candidate.cpu_cycles.abs_diff(reference.cpu_cycles));
    score = score.saturating_add(candidate.ppu_dots.abs_diff(reference.ppu_dots));

    for matches in [
        metrics.cpu_state_match,
        metrics.ppu_state_match,
        metrics.apu_state_match,
        metrics.mapper_state_match,
        metrics.controller_state_match,
        metrics.timing_state_match,
        metrics.bus_and_dma_state_match,
    ] {
        if matches == Smb1StateSyncMatch::Different {
            score = score.saturating_add(1_000);
        }
    }
    score
}

fn byte_difference(left: &[u8], right: &[u8]) -> (usize, u64) {
    left.iter().zip(right).fold(
        (0_usize, 0_u64),
        |(differing, absolute_delta), (&left, &right)| {
            (
                differing.saturating_add(usize::from(left != right)),
                absolute_delta.saturating_add(u64::from(left.abs_diff(right))),
            )
        },
    )
}

fn typed_field_differences(left: Smb1FrameState, right: Smb1FrameState) -> usize {
    [
        left.frame != right.frame,
        left.cpu_cycles != right.cpu_cycles,
        left.ppu_dots != right.ppu_dots,
        left.ppu_scanline != right.ppu_scanline,
        left.ppu_dot != right.ppu_dot,
        left.program_counter != right.program_counter,
        left.frame_rule != right.frame_rule,
        left.operation_mode != right.operation_mode,
        left.operation_task != right.operation_task,
        left.engine_subroutine != right.engine_subroutine,
        left.player_state != right.player_state,
        left.player_page != right.player_page,
        left.player_x != right.player_x,
        left.player_y != right.player_y,
        left.player_y_high != right.player_y_high,
        left.player_size != right.player_size,
        left.number_of_lives != right.number_of_lives,
        left.player_x_speed != right.player_x_speed,
        left.player_y_speed != right.player_y_speed,
        left.player_collision_bits != right.player_collision_bits,
        left.area_type != right.area_type,
        left.world_number != right.world_number,
        left.level_number != right.level_number,
        left.area_number != right.area_number,
        left.screen_left_x != right.screen_left_x,
        left.player_x_scroll != right.player_x_scroll,
        left.flagpole_collision_y != right.flagpole_collision_y,
        left.screen_routine_task != right.screen_routine_task,
        left.screen_timer != right.screen_timer,
        left.sprite0_hit_detect_flag != right.sprite0_hit_detect_flag,
        left.ppu_status != right.ppu_status,
    ]
    .into_iter()
    .filter(|different| *different)
    .count()
}

fn add_mismatch(score: &mut u64, left: u8, right: u8, penalty: u64) {
    if left != right {
        *score = score.saturating_add(penalty);
    }
}

fn state_fingerprint(machine: &NesMachine) -> u64 {
    let mut hasher = DefaultHasher::new();
    machine.state.hash(&mut hasher);
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use super::{legalize_smb1_reference_input, smb1_state_sync_progress, Smb1StateSyncMatch};
    use nes_core::{ControllerButton, FrameInput, NesMachine};

    fn test_machine() -> NesMachine {
        let mut rom = vec![0; 16 + 32 * 1024 + 8 * 1024];
        rom[0..4].copy_from_slice(b"NES\x1A");
        rom[4] = 2;
        rom[5] = 1;
        rom[6] = 1;
        NesMachine::new(nes_cartridge::Cartridge::from_bytes(&rom).expect("test ROM parses"))
            .expect("test machine constructs")
    }

    #[test]
    fn exact_state_equality_is_the_only_zero_score() {
        let reference = test_machine();
        let mut candidate = reference.clone();
        let exact = smb1_state_sync_progress(&candidate, &reference);
        assert!(exact.exact_state_match);
        assert_eq!(exact.score, 0);

        candidate.state.ram[0x047] = 1;
        let different = smb1_state_sync_progress(&candidate, &reference);
        assert!(!different.exact_state_match);
        assert_ne!(different.score, 0);
        assert_eq!(different.cpu_ram_differing_bytes, 1);
        assert_ne!(
            different.state_fingerprint,
            different.reference_state_fingerprint
        );
    }

    #[test]
    fn non_ram_mutable_state_prevents_exact_promotion() {
        let reference = test_machine();
        let mut candidate = reference.clone();
        candidate.state.cpu_open_bus = 1;
        let progress = smb1_state_sync_progress(&candidate, &reference);
        assert!(!progress.exact_state_match);
        assert_ne!(progress.score, 0);
        assert_eq!(
            progress.bus_and_dma_state_match,
            Smb1StateSyncMatch::Different
        );
    }

    #[test]
    fn contradictory_directions_are_neutralized_without_losing_actions() {
        let raw = FrameInput::new(
            ControllerButton::LEFT
                | ControllerButton::RIGHT
                | ControllerButton::UP
                | ControllerButton::DOWN
                | ControllerButton::A
                | ControllerButton::B,
            ControllerButton::LEFT | ControllerButton::RIGHT | ControllerButton::START,
        );
        let legal = legalize_smb1_reference_input(raw);
        assert_eq!(legal.port1, ControllerButton::A | ControllerButton::B);
        assert_eq!(legal.port2, ControllerButton::START);
    }
}
