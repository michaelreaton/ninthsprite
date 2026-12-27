//! Deterministic bounded worker parallelism for search execution.
//!
//! Every unit of work handed to this module must be a pure function of its own
//! input. Results are returned in the exact input order, so a parallel run
//! produces the same values, the same ordering, and therefore the same reports
//! as the equivalent sequential run. The worker count only changes wall-clock
//! time; it is never an input to any emulated state, score, or gate.

use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::thread;

/// Largest worker count accepted from configuration.
pub const MAX_WORKERS: usize = 256;

/// Environment variable read by the command line to set the worker count.
///
/// The command line is the only surface that reads it, so one fail-closed
/// validation applies to both `--workers` and the environment. A library
/// caller sets the limit through [`set_worker_limit`] instead.
pub const WORKERS_ENV: &str = "SEARCH_HARNESS_WORKERS";

/// Per-worker stack size. Emulator checkpoints are large by-value structures,
/// so keep worker stacks well above the platform default.
const WORKER_STACK_BYTES: usize = 16 * 1024 * 1024;

/// Explicit worker override; zero means "not configured".
static CONFIGURED_WORKERS: AtomicUsize = AtomicUsize::new(0);

/// Serializes the tests that change the process-wide worker limit.
#[cfg(test)]
pub(crate) static WORKER_LIMIT_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Record an explicit worker limit from the command line.
///
/// A limit of one keeps every search stage on the calling thread.
pub fn set_worker_limit(workers: usize) {
    CONFIGURED_WORKERS.store(workers.clamp(1, MAX_WORKERS), Ordering::Relaxed);
}

/// Return the effective worker limit.
///
/// Precedence is the explicit limit recorded by [`set_worker_limit`], then the
/// detected host parallelism, then one. Nothing here reads the environment:
/// the command line validates [`WORKERS_ENV`] and records the result, so an
/// unusable value fails before any emulation work instead of silently
/// selecting a different width.
#[must_use]
pub fn worker_limit() -> usize {
    let configured = CONFIGURED_WORKERS.load(Ordering::Relaxed);
    if configured != 0 {
        return configured;
    }
    thread::available_parallelism()
        .map_or(1, NonZeroUsize::get)
        .clamp(1, MAX_WORKERS)
}

/// Workers currently spawned by an outer parallel stage.
///
/// Search stages nest: a sweep window runs a search whose depths expand
/// concurrently. The outstanding count keeps the total spawned worker count
/// near the configured limit instead of multiplying at every nesting level.
static OUTSTANDING_WORKERS: AtomicUsize = AtomicUsize::new(0);

/// Map every item through `operation` and return the results in input order.
///
/// Work is claimed from a shared counter, so uneven per-item cost is balanced
/// across workers without changing the result order.
pub fn map_ordered<T, R, F>(items: &[T], operation: F) -> Vec<R>
where
    T: Sync,
    R: Send,
    F: Fn(usize, &T) -> R + Sync,
{
    map_ordered_with(worker_limit(), items, operation)
}

/// Largest number of workers a single stage may add beside its own caller.
///
/// Search stages nest: a sweep window runs a search whose depths expand
/// concurrently. The configured limit is therefore a bound on the workers
/// running at once across every nesting level, not a per-stage width. One
/// worker of each stage is the calling thread, which an outer stage already
/// charged, so the additional workers are limited to one below the configured
/// count. Each worker releases its claim as soon as it runs out of items, so a
/// stage that outlives its siblings regains that capacity.
fn spawnable_workers() -> usize {
    worker_limit().saturating_sub(1)
}

/// Map every item through `operation` with an explicit worker count.
pub fn map_ordered_with<T, R, F>(workers: usize, items: &[T], operation: F) -> Vec<R>
where
    T: Sync,
    R: Send,
    F: Fn(usize, &T) -> R + Sync,
{
    let workers = workers.clamp(1, MAX_WORKERS).min(items.len());
    if workers <= 1 {
        return items
            .iter()
            .enumerate()
            .map(|(index, item)| operation(index, item))
            .collect();
    }
    let next = AtomicUsize::new(0);
    let operation = &operation;
    let next = &next;
    let claim = |produced: &mut Vec<(usize, R)>| loop {
        let index = next.fetch_add(1, Ordering::Relaxed);
        let Some(item) = items.get(index) else {
            break;
        };
        produced.push((index, operation(index, item)));
    };
    let claim = &claim;
    // The calling thread is always one of the workers, so only the remaining
    // workers are spawned. Each spawned worker is charged against the shared
    // budget before it starts and releases that claim when it runs out of
    // items, which holds concurrently running workers within the configured
    // limit while returning capacity to whichever stage is still working. A
    // worker thread that cannot be created is not an error: the remaining
    // workers and the calling thread claim every item that is left.
    let collected = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers.saturating_sub(1));
        for worker in 0..workers.saturating_sub(1) {
            let Some(charge) = WorkerCharge::claim(spawnable_workers()) else {
                break;
            };
            let Ok(handle) = thread::Builder::new()
                .name(format!("search-worker-{worker}"))
                .stack_size(WORKER_STACK_BYTES)
                .spawn_scoped(scope, move || {
                    let mut produced = Vec::new();
                    claim(&mut produced);
                    drop(charge);
                    produced
                })
            else {
                break;
            };
            handles.push(handle);
        }
        let mut produced = Vec::new();
        claim(&mut produced);
        let mut collected = vec![produced];
        collected.extend(handles.into_iter().map(|handle| match handle.join() {
            Ok(produced) => produced,
            Err(payload) => std::panic::resume_unwind(payload),
        }));
        collected
    });
    let mut slots = Vec::with_capacity(items.len());
    slots.resize_with(items.len(), || None);
    for produced in collected {
        for (index, value) in produced {
            slots[index] = Some(value);
        }
    }
    slots
        .into_iter()
        .map(|slot| slot.expect("every work item is produced exactly once"))
        .collect()
}

/// One worker's claim on the shared budget, released when that worker stops.
struct WorkerCharge;

impl WorkerCharge {
    /// Claim one worker while at most `spawnable` are already claimed.
    ///
    /// The claim is taken first and returned when it would exceed the bound,
    /// so concurrent stages cannot both observe the same free capacity.
    fn claim(spawnable: usize) -> Option<Self> {
        if OUTSTANDING_WORKERS.fetch_add(1, Ordering::Relaxed) < spawnable {
            return Some(Self);
        }
        OUTSTANDING_WORKERS.fetch_sub(1, Ordering::Relaxed);
        None
    }
}

impl Drop for WorkerCharge {
    fn drop(&mut self) {
        OUTSTANDING_WORKERS.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Lock a worker slot, ignoring poisoning from a task that already panicked.
fn lock<T>(value: &Mutex<T>) -> MutexGuard<'_, T> {
    value.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Run two independent closures concurrently and return both results.
///
/// Falls back to sequential execution when the configured limit leaves no
/// capacity and when a worker thread cannot be created.
pub fn join<A, B, RA, RB>(first: A, second: B) -> (RA, RB)
where
    A: FnOnce() -> RA + Send,
    B: FnOnce() -> RB + Send,
    RA: Send,
    RB: Send,
{
    let Some(charge) = WorkerCharge::claim(spawnable_workers()) else {
        let first = first();
        return (first, second());
    };
    // The first task is claimed from a shared slot so it runs exactly once, on
    // whichever thread reaches it first. That keeps a worker thread that could
    // not be created from losing the task.
    let pending = Mutex::new(Some(first));
    let produced = Mutex::new(None);
    let pending = &pending;
    let produced = &produced;
    let run_first = || {
        let task = lock(pending).take();
        if let Some(task) = task {
            let value = task();
            *lock(produced) = Some(value);
        }
    };
    let run_first = &run_first;
    let second = thread::scope(|scope| {
        let handle = thread::Builder::new()
            .name("search-join".to_string())
            .stack_size(WORKER_STACK_BYTES)
            .spawn_scoped(scope, move || {
                run_first();
                drop(charge);
            });
        let second = second();
        if let Ok(handle) = handle {
            if let Err(payload) = handle.join() {
                std::panic::resume_unwind(payload);
            }
        }
        run_first();
        second
    });
    let first = lock(produced)
        .take()
        .expect("the first task is claimed exactly once");
    (first, second)
}

#[cfg(test)]
mod tests {
    use super::{join, map_ordered, map_ordered_with, set_worker_limit, worker_limit, MAX_WORKERS};
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn mapped_results_keep_input_order() {
        let items = (0..1000_usize).collect::<Vec<_>>();
        let parallel = map_ordered_with(8, &items, |index, item| {
            assert_eq!(index, *item);
            item * 2
        });
        let sequential = map_ordered_with(1, &items, |_, item| item * 2);
        assert_eq!(parallel, sequential);
        assert_eq!(
            parallel,
            items.iter().map(|item| item * 2).collect::<Vec<_>>()
        );
    }

    #[test]
    fn nested_stages_stay_within_the_configured_worker_limit() {
        const LIMIT: usize = 4;
        let guard = super::WORKER_LIMIT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let previous = worker_limit();
        set_worker_limit(LIMIT);
        let running = AtomicUsize::new(0);
        let peak = AtomicUsize::new(0);
        let outer = (0..LIMIT * 2).collect::<Vec<_>>();
        let inner = (0..LIMIT * 2).collect::<Vec<_>>();
        map_ordered(&outer, |_, _| {
            map_ordered(&inner, |_, _| {
                let live = running.fetch_add(1, Ordering::SeqCst) + 1;
                peak.fetch_max(live, Ordering::SeqCst);
                std::thread::sleep(std::time::Duration::from_millis(2));
                running.fetch_sub(1, Ordering::SeqCst);
            });
        });
        let observed = peak.load(Ordering::SeqCst);
        set_worker_limit(previous);
        drop(guard);
        assert!(
            observed <= LIMIT,
            "nested stages ran {observed} workers at once for a limit of {LIMIT}"
        );
    }

    #[test]
    fn a_single_worker_runs_both_join_tasks_in_order() {
        let guard = super::WORKER_LIMIT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let previous = worker_limit();
        set_worker_limit(1);
        let results = join(|| "first", || "second");
        set_worker_limit(previous);
        drop(guard);
        assert_eq!(results, ("first", "second"));
    }

    #[test]
    fn joined_tasks_both_produce_their_result() {
        let guard = super::WORKER_LIMIT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let previous = worker_limit();
        set_worker_limit(4);
        let results = join(|| (1..=10).sum::<u32>(), || "second");
        set_worker_limit(previous);
        drop(guard);
        assert_eq!(results, (55, "second"));
    }

    #[test]
    fn configured_worker_limit_is_bounded() {
        let guard = super::WORKER_LIMIT_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        set_worker_limit(usize::MAX);
        assert_eq!(worker_limit(), MAX_WORKERS);
        set_worker_limit(1);
        assert_eq!(worker_limit(), 1);
        drop(guard);
    }
}
