//! Named SMB1 search scenarios, so a change can be judged in minutes.
//!
//! Every measurement in this harness used to start at power-on, which meant
//! five to twenty minutes of replaying solved ground before reaching whatever
//! was actually being tested. That cost is what made the search hard to
//! improve: a wrong guess and a right one took the same twenty minutes to tell
//! apart, so few guesses got tested.
//!
//! A scenario removes it. Each one names a place the search has to get
//! through, reaches it by replaying a prefix of a route the search itself
//! produced — legal input, no seeded state — and then gives the search a small
//! budget and a condition to meet. The suite is a capability check and a cost
//! benchmark at once: it says whether each known trap is still solvable, and
//! how many frames it took to find out.

use std::fmt;
use std::time::Instant;

use nes_core::NesMachine;
use serde::{Deserialize, Serialize};

use crate::smb1_pathfind::{pathfind_smb1_from, Smb1PathfindConfig, Smb1PathfindOutcome};
use crate::smb1_route::Smb1RouteMap;
use crate::HarnessError;

/// Stable schema identifier for scenario reports.
pub const SMB1_SCENARIO_SCHEMA: &str = "nes-smb1-search-scenarios";
/// Current schema revision.
pub const SMB1_SCENARIO_SCHEMA_VERSION: u32 = 1;

/// What a scenario asks the search to achieve.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Smb1ScenarioTarget {
    /// Reach a named area context, spelled as the route map prints it.
    ReachArea {
        /// Context spelling, for example `w1/a3/$26`.
        area: String,
    },
    /// Bring the remaining distance to the 8-4 axe to at most this.
    DistanceAtMost {
        /// Remaining world-X pixels.
        distance: u32,
    },
}

impl fmt::Display for Smb1ScenarioTarget {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ReachArea { area } => write!(formatter, "reach {area}"),
            Self::DistanceAtMost { distance } => write!(formatter, "distance <= {distance}"),
        }
    }
}

/// One named place the search has to get through.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Smb1Scenario {
    /// Human-readable name, used to select and to report.
    pub name: String,
    /// What this scenario is testing, for someone reading the report.
    pub about: String,
    /// Route whose prefix reaches the starting position, relative to the
    /// manifest's own directory. Absent means start from power-on.
    #[serde(default)]
    pub prefix: Option<String>,
    /// Frames of that route to replay before the search takes over.
    #[serde(default)]
    pub prefix_frames: usize,
    /// Frames the search may commit before the scenario is failed.
    pub budget_frames: usize,
    /// Wall-clock seconds this scenario may take before it is failed.
    ///
    /// A frame budget does not bound the work: a search that thrashes commits
    /// nothing and never reaches it. Without this a single hard scenario runs
    /// until someone kills the suite, which is what a fast iteration loop
    /// exists to prevent. Zero means no limit.
    #[serde(default)]
    pub deadline_seconds: u64,
    /// The condition that counts as passing.
    pub target: Smb1ScenarioTarget,
}

/// A manifest of scenarios.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Smb1ScenarioManifest {
    /// The scenarios, in the order they should be run.
    pub scenarios: Vec<Smb1Scenario>,
}

/// What running one scenario showed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Smb1ScenarioResult {
    /// Which scenario this is.
    pub name: String,
    /// Whether the target was met.
    pub passed: bool,
    /// Frames the search committed, excluding the replayed prefix.
    pub committed_frames: usize,
    /// Frames simulated across all planning. The cost measure.
    pub simulated_frames: usize,
    /// Simulated frames per committed frame, the search's efficiency.
    pub frames_per_committed: u64,
    /// Wall-clock milliseconds, including replaying the prefix.
    pub elapsed_ms: u64,
    /// Why the run stopped.
    pub outcome: Smb1PathfindOutcome,
    /// Whether the scenario ran out of wall clock rather than reaching a
    /// verdict, which is a failure of the budget rather than of the search.
    pub timed_out: bool,
    /// Area the route ended in.
    pub final_area: String,
    /// Remaining distance to the 8-4 axe at the end.
    pub final_distance: Option<u32>,
    /// Deaths left on the committed route.
    pub deaths: usize,
}

/// The whole suite's result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Smb1ScenarioReport {
    /// Stable schema identifier.
    pub schema: &'static str,
    /// Schema revision.
    pub schema_version: u32,
    /// How many scenarios met their target.
    pub passed: usize,
    /// How many were run.
    pub total: usize,
    /// Total frames simulated across the suite, the headline cost number.
    pub simulated_frames: usize,
    /// Total wall-clock milliseconds.
    pub elapsed_ms: u64,
    /// One row per scenario.
    pub results: Vec<Smb1ScenarioResult>,
    /// Boundary on how this report may be read.
    pub evidence_boundary: &'static str,
}

/// Run one scenario and report what it showed.
///
/// `prefix` is the already-loaded route this scenario resumes from; the caller
/// resolves and loads it, because file access is the caller's business.
///
/// # Errors
///
/// Returns an error when a frame exceeds its instruction budget.
pub fn run_scenario(
    scenario: &Smb1Scenario,
    machine: NesMachine,
    prefix: &[nes_core::FrameInput],
    map: &Smb1RouteMap,
    config: &Smb1PathfindConfig,
) -> Result<Smb1ScenarioResult, HarnessError> {
    let taken = prefix.len().min(scenario.prefix_frames);
    let started = Instant::now();
    let bounded = Smb1PathfindConfig {
        max_frames: taken.saturating_add(scenario.budget_frames),
        deadline_seconds: scenario.deadline_seconds,
        ..config.clone()
    };
    let run = pathfind_smb1_from(
        machine,
        &prefix[..taken],
        map,
        &bounded,
        |_| {},
        |_| {},
        |_, _| Ok(()),
    )?;
    let elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let distance = map.distance_for_machine(&run.machine);
    let final_area = distance.map_or_else(|| "none".to_string(), |d| d.context.to_string());
    let final_distance = distance.and_then(|d| d.x_to_game_end);
    let passed = match &scenario.target {
        Smb1ScenarioTarget::ReachArea { area } => &final_area == area,
        Smb1ScenarioTarget::DistanceAtMost { distance } => {
            final_distance.is_some_and(|reached| reached <= *distance)
        }
    };
    let committed_frames = run.report.frames.saturating_sub(taken);
    Ok(Smb1ScenarioResult {
        name: scenario.name.clone(),
        timed_out: run.report.outcome == Smb1PathfindOutcome::TimeBudgetExhausted,
        passed,
        committed_frames,
        simulated_frames: run.report.simulated_frames,
        frames_per_committed: u64::try_from(run.report.simulated_frames)
            .unwrap_or(u64::MAX)
            .checked_div(u64::try_from(committed_frames).unwrap_or(1).max(1))
            .unwrap_or(0),
        elapsed_ms,
        outcome: run.report.outcome,
        final_area,
        final_distance,
        deaths: run.report.deaths,
    })
}

/// Assemble the suite's report from its rows.
#[must_use]
pub fn scenario_report(results: Vec<Smb1ScenarioResult>, elapsed_ms: u64) -> Smb1ScenarioReport {
    Smb1ScenarioReport {
        schema: SMB1_SCENARIO_SCHEMA,
        schema_version: SMB1_SCENARIO_SCHEMA_VERSION,
        passed: results.iter().filter(|result| result.passed).count(),
        total: results.len(),
        simulated_frames: results
            .iter()
            .map(|result| result.simulated_frames)
            .sum::<usize>(),
        elapsed_ms,
        results,
        evidence_boundary:
            "each row is one own-core run resuming from a legal-input prefix of a route this \
             search produced; no state is seeded and no impossible input is used. The simulated \
             frame counts include replaying that prefix, so they compare across changes to the \
             search but not against a run started from power-on.",
    }
}
