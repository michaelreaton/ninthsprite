//! Bounded checks against the retained SingleStepTests corpus.

use nes_runner::vectors::run_vectors;

#[test]
#[ignore = "needs tools/fetch-test-roms.sh"]
fn first_single_step_vectors_match_cpu_state_and_bus_cycles_with_test_roms() {
    let report =
        run_vectors(rom_paths::cpu_vectors("6502/v1/00.json"), 32).expect("run 6502 vectors");
    assert_eq!(report.checked, 32);
    assert_eq!(report.passed, 32);
    assert_eq!(report.cycle_count_matches, 32);
    assert_eq!(report.first_failure, None);
}
