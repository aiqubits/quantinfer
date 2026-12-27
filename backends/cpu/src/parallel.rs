//! Reusable, bounded CPU worker pools. CpuScalar remains a cheap Copy handle.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, OnceLock};

use quantinfer_kernel::{KernelError, Result};
use rayon::ThreadPool;

use crate::CpuScalar;

type Pools = VecDeque<(usize, Arc<ThreadPool>)>;
static POOLS: OnceLock<Mutex<Pools>> = OnceLock::new();

impl CpuScalar {
    /// Requested parallelism, limited to the CPUs available to this process.
    pub fn effective_threads(&self) -> usize {
        if self.config.threads <= 1 {
            return 1;
        }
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
