//! Generic periodic frame-rule timing.
//!
//! A frame rule does not change the observed milestone interval. It changes
//! when a game is allowed to advance after that milestone. Keep both values:
//! raw frames are the search signal, while effective frames are the
//! rule-boundary signal used for displayed timing and promotion.

use serde::Serialize;

/// Direction in which a game's phase counter advances between rule boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FrameRuleDirection {
    /// The phase increases toward the boundary phase.
    Ascending,
    /// The phase decreases toward the boundary phase.
    Descending,
}

/// Configuration for a periodic progression rule.
///
/// The phase is sampled at the same milestone boundaries used to measure the
/// raw interval. `boundary_phase` is the phase value after a rule boundary has
/// fired. A game without a periodic rule uses `Option<FrameRuleConfig>` at its
/// profile layer rather than inventing a period of one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct FrameRuleConfig {
    /// Stable profile identifier for reports and other-game configuration.
    pub name: &'static str,
    /// Number of frames between periodic boundaries.
    pub period: u16,
    /// Phase value observed after the boundary action has fired.
    pub boundary_phase: u8,
    /// Direction of phase movement between boundaries.
    pub direction: FrameRuleDirection,
}

impl FrameRuleConfig {
    /// Construct a periodic rule configuration.
    ///
    /// The caller owns the profile contract, so invalid values are rejected
    /// when the timing is evaluated instead of being silently normalized.
    #[must_use]
    pub const fn new(
        name: &'static str,
        period: u16,
        boundary_phase: u8,
        direction: FrameRuleDirection,
    ) -> Self {
        Self {
            name,
            period,
            boundary_phase,
            direction,
        }
    }

    /// Evaluate a raw interval against this periodic rule.
    ///
    /// `effective_frames` is the first rule boundary at or after the finish
    /// milestone, measured from the start milestone. `next_boundary_wait_frames`
    /// is therefore the exact amount of raw time still hidden by the current
    /// rule. A negative effective-frame delta is a real rule-level timing gain;
    /// a negative raw delta with an effective delta of zero is a sub-rule gain.
    #[must_use]
    pub fn evaluate(
        self,
        raw_frames: u64,
        start_phase: u8,
        finish_phase: u8,
    ) -> Option<FrameRuleTiming> {
        if self.period == 0 || u16::from(self.boundary_phase) >= self.period {
            return None;
        }
        let period = u64::from(self.period);
        let next_boundary_wait_frames = u64::from(self.frames_to_boundary(finish_phase));
        let effective_frames = raw_frames.saturating_add(next_boundary_wait_frames);
        let first_boundary_frames = u64::from(self.frames_to_boundary(start_phase));
        let effective_rule_index = if effective_frames < first_boundary_frames {
            0
        } else {
            (effective_frames - first_boundary_frames) / period
        };
        let frames_to_previous_rule = (effective_rule_index > 0).then(|| {
            let previous_boundary = effective_frames.saturating_sub(period);
            raw_frames.saturating_sub(previous_boundary)
        });
        Some(FrameRuleTiming {
            config: self,
            raw_frames,
            start_phase,
            finish_phase,
            effective_frames,
            effective_rule_index,
            next_boundary_wait_frames,
            frames_to_previous_rule,
        })
    }

    /// Return the number of phase steps to the next boundary.
    #[must_use]
    pub fn frames_to_boundary(self, phase: u8) -> u16 {
        if self.period == 0 || u16::from(self.boundary_phase) >= self.period {
            return 0;
        }
        let period = self.period;
        let phase = u16::from(phase) % period;
        match self.direction {
            FrameRuleDirection::Ascending => {
                (u16::from(self.boundary_phase) + period - phase) % period
            }
            FrameRuleDirection::Descending => {
                (phase + period - u16::from(self.boundary_phase)) % period
            }
        }
    }
}

/// Raw and rule-adjusted timing for one measured interval.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct FrameRuleTiming {
    /// Rule configuration that produced this result.
    pub config: FrameRuleConfig,
    /// Observed raw level/segment interval.
    pub raw_frames: u64,
    /// Phase at the start milestone.
    pub start_phase: u8,
    /// Phase at the finish milestone.
    pub finish_phase: u8,
    /// First rule boundary at or after the finish milestone.
    pub effective_frames: u64,
    /// Zero-based boundary slot relative to the first boundary after start.
    pub effective_rule_index: u64,
    /// Raw frames hidden by the current rule window.
    pub next_boundary_wait_frames: u64,
    /// Raw frames that must be removed to reach the previous rule boundary,
    /// when a previous boundary exists.
    pub frames_to_previous_rule: Option<u64>,
}

#[cfg(test)]
mod tests {
    use super::{FrameRuleConfig, FrameRuleDirection};

    const DESCENDING: FrameRuleConfig =
        FrameRuleConfig::new("test-descending", 21, 20, FrameRuleDirection::Descending);
    const ASCENDING: FrameRuleConfig =
        FrameRuleConfig::new("test-ascending", 4, 0, FrameRuleDirection::Ascending);

    #[test]
    fn preserves_sub_rule_improvement_inside_same_boundary_slot() {
        let slower = DESCENDING
            .evaluate(1000, 2, 10)
            .expect("valid descending rule");
        let faster = DESCENDING
            .evaluate(999, 2, 11)
            .expect("valid descending rule");
        assert!(faster.raw_frames < slower.raw_frames);
        assert_eq!(faster.effective_frames, slower.effective_frames);
        assert_eq!(faster.effective_rule_index, slower.effective_rule_index);
        assert!(faster.next_boundary_wait_frames > slower.next_boundary_wait_frames);
    }

    #[test]
    fn reports_rule_boundary_crossing_as_effective_gain() {
        let later = DESCENDING
            .evaluate(1000, 2, 10)
            .expect("valid descending rule");
        let earlier = DESCENDING
            .evaluate(984, 2, 5)
            .expect("valid descending rule");
        assert_eq!(later.effective_frames - earlier.effective_frames, 21);
        assert_eq!(later.effective_rule_index - earlier.effective_rule_index, 1);
        assert_eq!(earlier.frames_to_previous_rule, Some(15));
    }

    #[test]
    fn supports_ascending_phase_rules() {
        assert_eq!(ASCENDING.frames_to_boundary(3), 1);
        assert_eq!(ASCENDING.frames_to_boundary(0), 0);
        let timing = ASCENDING.evaluate(6, 1, 3).expect("valid ascending rule");
        assert_eq!(timing.next_boundary_wait_frames, 1);
        assert_eq!(timing.effective_frames, 7);
    }

    #[test]
    fn rejects_invalid_period_or_boundary() {
        assert!(
            FrameRuleConfig::new("zero", 0, 0, FrameRuleDirection::Ascending)
                .evaluate(1, 0, 0)
                .is_none()
        );
        assert!(
            FrameRuleConfig::new("out-of-range", 4, 4, FrameRuleDirection::Ascending)
                .evaluate(1, 0, 0)
                .is_none()
        );
    }
}
