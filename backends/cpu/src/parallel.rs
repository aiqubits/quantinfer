//! Reusable, bounded CPU worker pools. CpuScalar remains a cheap Copy handle.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, OnceLock};

use quantinfer_kernel::{KernelError, Result};
use rayon::ThreadPool;

use crate::CpuScalar;

type Pools = VecDeque<(usize, Arc<ThreadPool>)>;
static POOLS: OnceLock<Mutex<Pools>> = OnceLock::new();

#[cfg(test)]
thread_local! {
    static PROBES: std::cell::Cell<usize> = const {std::cell::Cell::new(0)};
}

impl CpuScalar {
    /// Requested parallelism, limited to the CPUs available to this process.
    pub fn effective_threads(&self) -> usize {
        if let Some(threads) = self.forward_threads {
            return threads.get();
        }
        self.current_thread_limit()
    }

    pub(crate) fn current_thread_limit(&self) -> usize {
        if self.config.threads <= 1 {
            return 1;
        }
        #[cfg(test)]
        PROBES.set(PROBES.get() + 1);
        self.config.threads.min(
            std::thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(1),
        )
    }

    #[cfg(test)]
    pub(crate) fn worker_pool(&self) -> Result<Arc<ThreadPool>> {
        Self::pool_for(self.effective_threads())
    }

    /// Pass the bounded thread count already used to partition the call.
    /// Avoid a second OS affinity/cgroup query inside the same operator.
    pub(crate) fn pool_for(threads: usize) -> Result<Arc<ThreadPool>> {
        let mut pools = POOLS
            .get_or_init(Mutex::default)
            .lock()
            .map_err(|_| KernelError::InvalidInput("CPU pool registry was poisoned".into()))?;
        if let Some(index) = pools.iter().position(|(count, _)| *count == threads) {
            let entry = pools.remove(index).expect("existing CPU pool");
            let pool = Arc::clone(&entry.1);
            pools.push_back(entry);
            return Ok(pool);
        }
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .thread_name(|index| format!("quantinfer-cpu-{index}"))
                .build()
                .map_err(|error| KernelError::InvalidInput(format!("CPU pool: {error}")))?,
        );
        // Retain at most four configurations. In-flight calls retain their Arc;
        // eviction never invalidates their borrowed inputs or pending work.
        let retired = (pools.len() == 4).then(|| pools.pop_front());
        pools.push_back((threads, Arc::clone(&pool)));
        drop(pools);
        drop(retired);
        Ok(pool)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use quantinfer_kernel::KernelBackend;

    #[test]
    fn thread_budget_is_local_to_one_stack_and_refreshed_at_each_invocation() {
        let cpu = CpuScalar::new().with_threads(2);
        let start = PROBES.get();
        for pass in 1..=2 {
            cpu.with_forward_backend(|current| {
                assert_eq!(cpu.config(), current.config());
                let bound = current.effective_threads();
                assert!((1..=2).contains(&bound));
                for _ in 0..256 {
                    assert_eq!(current.effective_threads(), bound);
                }
                assert_eq!(current.with_threads(1).effective_threads(), 1);
                assert!(current.with_threads(3).forward_threads.is_none());
            });
            assert_eq!(PROBES.get() - start, pass);
        }
        // Unscoped kernel callers still re-query. A single-thread model
        // does not require a probe, even with a multi-thread caller.
        cpu.effective_threads();
        cpu.effective_threads();
        cpu.with_threads(1).with_forward_backend(|single| {
            assert_eq!(single.effective_threads(), 1);
        });
        assert_eq!(PROBES.get() - start, 4);
        assert!(cpu.forward_threads.is_none());

        // A nested forward may run under a different affinity mask. It
        // must resolve its own limit, even on an already-scoped handle.
        let mut prior = cpu;
        prior.forward_threads = std::num::NonZeroUsize::new(8);
        prior.with_forward_backend(|next| {
            assert!((1..=2).contains(&next.effective_threads()));
        });
        assert_eq!(PROBES.get() - start, 5);
    }
}
