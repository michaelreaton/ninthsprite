//! The native block cache is shared by the whole process, not per thread.
//!
//! These live in their own integration binary because they read the
//! process-wide JIT counters, which any other test running native blocks
//! beside them would move.

#![cfg(all(feature = "jit", any(target_arch = "aarch64", target_arch = "x86_64")))]

use std::path::PathBuf;
use std::thread;

use nes_core::{jit_stats, ExecutionEngine, FrameInput, NesMachine};

/// Run the same headless JIT frames on `workers` freshly spawned threads and
/// return how many blocks that batch had to compile.
fn compilations_for_a_batch_of_new_threads(rom_path: &PathBuf, workers: usize) -> u64 {
    let before = jit_stats().compiled_blocks;
    thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| {
                let mut machine = NesMachine::from_file(rom_path).expect("SMB1 loads");
                machine
                    .set_execution_engine(ExecutionEngine::Jit)
                    .expect("JIT is available");
                machine.reset();
                machine.set_video_output_enabled(false);
                for _ in 0..120 {
                    machine
                        .run_frame(FrameInput::new(0, 0), 2_000_000)
                        .expect("JIT frame");
                }
            });
        }
    });
    jit_stats().compiled_blocks - before
}

/// A thread that has never run before reuses the blocks another thread built.
///
/// Cranelift leaks a module's finalized code when the module is dropped, so a
/// per-thread cache leaked every short-lived worker's compiled blocks and made
/// a long parallel search grow without bound. Compiling once for the process
/// is what keeps that memory bounded, so the second batch of brand new threads
/// must find every block already built.
#[test]
#[ignore = "needs NES_SMB1_ROM"]
fn fresh_threads_reuse_already_compiled_blocks_with_smb1() {
    let rom_path = rom_paths::smb1();
    if !rom_path.exists() {
        return;
    }

    let first = compilations_for_a_batch_of_new_threads(&rom_path, 4);
    let second = compilations_for_a_batch_of_new_threads(&rom_path, 4);

    assert!(
        first > 0,
        "the first batch of threads compiled no blocks, so this proves nothing"
    );
    assert_eq!(
        second, 0,
        "{second} blocks were compiled again by threads that ran identical frames"
    );
}
