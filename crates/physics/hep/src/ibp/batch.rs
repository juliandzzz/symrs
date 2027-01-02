//! Ordered, lazily provisioned Rayon batches for flow and modular reconstruction.

use std::sync::OnceLock;

use rayon::prelude::*;

pub(crate) struct BatchPool {
    threads: usize,
    dedicated: OnceLock<Result<rayon::ThreadPool, String>>,
}

impl BatchPool {
    pub(crate) fn new(threads: usize) -> Self {
        Self {
            threads,
            dedicated: OnceLock::new(),
        }
    }

    pub(crate) fn workers(&self) -> usize {
        match self.threads {
            0 => rayon::current_num_threads(),
            1 => 1,
            limit if rayon::current_thread_index().is_some() => {
                limit.min(rayon::current_num_threads())
            }
            limit => limit,
        }
    }

    pub(crate) fn map<T: Sync, U: Send>(
        &self,
        items: &[T],
        map: impl Fn(&T) -> U + Sync,
    ) -> Result<Vec<U>, String> {
        let workers = self.workers();
        if items.len() < 2 || workers == 1 {
            return Ok(items.iter().map(map).collect());
        }
        let ambient = rayon::current_num_threads();

        let active = symrs_core::ActiveCancellation::snapshot();
        let run = || {
            items
                .par_iter()
                .map(|item| active.enter(|| map(item)))
                .collect()
        };
        // A smaller explicit budget must also bound nested point batches and
        // structured elimination, not just the number of outer prime tasks.
        if workers == ambient || (workers > ambient && items.len() <= ambient) {
            return Ok(run());
        }
        let pool = self.dedicated.get_or_init(|| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(workers.min(items.len()))
                .build()
                .map_err(|error| error.to_string())
        });
        pool.as_ref()
            .map(|pool| pool.install(run))
            .map_err(Clone::clone)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn nested_and_matching_requests_reuse_the_ambient_pool() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        pool.install(|| {
            for threads in [0, 2, 4] {
                let batch = BatchPool::new(threads);
                let output = batch
                    .map(&[1, 2, 3, 4], |&x| {
                        assert!(pool.current_thread_index().is_some());
                        x * x
                    })
                    .unwrap();
                assert_eq!(output, [1, 4, 9, 16]);
            }
        });
    }

    #[test]
    fn worker_tasks_observe_the_callers_deadline() {
        let batch = BatchPool::new(2);
        let results = symrs_core::with_timeout(std::time::Duration::ZERO, || {
            batch
                .map(&[0; 8], |_| symrs_core::check_cancelled())
                .unwrap()
        });
        assert_eq!(results, vec![Err(symrs_core::Cancelled::timeout()); 8]);
    }

    #[test]
    fn serial_batches_stay_on_the_caller() {
        let caller = thread::current().id();
        for (threads, items) in [(1, &[1, 2, 3][..]), (2, &[1][..])] {
            let ids = BatchPool::new(threads)
                .map(items, |_| thread::current().id())
                .unwrap();
            assert_eq!(ids, vec![caller; items.len()]);
        }
    }

    #[test]
    fn repeated_custom_batches_reuse_the_same_workers() {
        let width = if rayon::current_num_threads() == 2 {
            3
        } else {
            2
        };
        let batch = BatchPool::new(width);
        let mut ids = std::collections::HashSet::new();
        for _ in 0..=width {
            ids.extend(
                batch
                    .map(&[0; 16], |_| {
                        assert_eq!(rayon::current_num_threads(), width);
                        thread::current().id()
                    })
                    .unwrap(),
            );
        }
        assert!(ids.len() <= width);
    }
}
