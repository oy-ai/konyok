use std::thread;

use crate::compute::{
    affinity::{CoreId, set_for_current},
    threadpool::{
        compute_task::ComputeTask,
        scheduler::{
            aside::AsideScheduler, dispatcher::DispatcherScheduler, naive::NaiveScheduler,
        },
    },
};

pub mod aside;
pub mod dispatcher;
pub mod naive;

/// Spin iterations before a waiting worker starts yielding (konyok patch).
const BACKOFF_SPINS: u32 = 64;
/// `yield_now` calls after the spins before the worker parks (konyok patch).
const BACKOFF_YIELDS: u32 = 64;
/// One park of a waiting worker. Nothing unparks it: a task becomes ready
/// through atomics other workers bump, so the park is a short timed sleep
/// that bounds the wake-up latency (konyok patch).
const BACKOFF_PARK: std::time::Duration = std::time::Duration::from_micros(50);

/// Bounded wait of a worker on a condition another thread sets: spin a little,
/// then yield, then park in short timed sleeps. An oversubscribed or niced pool
/// no longer burns every core while it waits on a predecessor (konyok patch,
/// upstream: a pure `spin_loop`).
pub(crate) struct Backoff {
    step: u32,
}

impl Backoff {
    pub(crate) const fn new() -> Self {
        Self { step: 0 }
    }

    /// Waits one step; each call waits as long as or longer than the last.
    pub(crate) fn snooze(&mut self) {
        if self.step < BACKOFF_SPINS {
            std::hint::spin_loop();
        } else if self.step < BACKOFF_SPINS + BACKOFF_YIELDS {
            thread::yield_now();
        } else {
            thread::park_timeout(BACKOFF_PARK);
        }
        self.step = self.step.saturating_add(1);
    }

    /// Starts over at the spin phase after progress.
    pub(crate) fn reset(&mut self) {
        self.step = 0;
    }
}

pub enum SchedulerVariant {
    Naive,
    Aside,
    Dispatcher,
}

pub const MAX_STACK_SIZE: usize = 16 * 1024 * 1024;
pub const DEFAULT_STACK_SIZE: usize = 64 * 1024 * 1024;

fn resolve_stack_size() -> usize {
    if let Ok(value) = std::env::var("CUBECL_CPU_STACK_SIZE")
        && let Ok(bytes) = value.parse::<usize>()
    {
        return bytes.max(MAX_STACK_SIZE);
    }
    if let Ok(value) = std::env::var("CUBECL_CPU_STACK_MB")
        && let Ok(mb) = value.parse::<usize>()
    {
        return (mb.saturating_mul(1024 * 1024)).max(MAX_STACK_SIZE);
    }
    DEFAULT_STACK_SIZE
}

pub enum Scheduler {
    Naive(NaiveScheduler),
    Aside(AsideScheduler),
    Dispatcher(DispatcherScheduler),
}

impl Scheduler {
    pub fn new(option: SchedulerVariant) -> Self {
        match option {
            SchedulerVariant::Naive => Scheduler::Naive(NaiveScheduler::new()),
            SchedulerVariant::Aside => Scheduler::Aside(AsideScheduler::new()),
            SchedulerVariant::Dispatcher => Scheduler::Dispatcher(DispatcherScheduler::new()),
        }
    }

    pub fn send(&mut self, index: usize, task: ComputeTask) {
        match self {
            Scheduler::Naive(naive) => naive.send(index, task),
            Scheduler::Aside(aside) => aside.send(index, task),
            Scheduler::Dispatcher(dispatcher) => dispatcher.send(index, task),
        }
    }

    /// Grows the pool so it has at least `n` workers, spawning threads as needed.
    /// Called before dispatching a parallel cube whose unit count exceeds the
    /// current worker count. Only the `Dispatcher` (the variant the threadpool
    /// actually builds) grows; the experimental fixed-pool variants no-op.
    pub fn ensure_workers(&mut self, n: usize) {
        match self {
            Scheduler::Naive(_) | Scheduler::Aside(_) => {}
            Scheduler::Dispatcher(dispatcher) => dispatcher.ensure_workers(n),
        }
    }
}

trait Worker: Sized + Send + 'static {
    fn work(self);
    fn spawn_thread(self, core_id: CoreId) {
        thread::Builder::new()
            .stack_size(resolve_stack_size())
            .spawn(move || {
                set_for_current(core_id);
                self.work()
            })
            .unwrap();
    }
}
