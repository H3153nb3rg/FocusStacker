//! Measures where the time of a stack goes.

use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Steps in the order in which they were first finished. Several threads can add to it.
#[derive(Debug, Default)]
pub struct Times(Mutex<Vec<(&'static str, Duration)>>);

impl Times {
    pub fn measure<T>(&self, step: &'static str, work: impl FnOnce() -> T) -> T {
        let start = Instant::now();
        let result = work();
        let elapsed = start.elapsed();
        let mut steps = self.0.lock().unwrap_or_else(|e| e.into_inner());
        match steps.iter_mut().find(|(name, _)| *name == step) {
            Some((_, sum)) => *sum += elapsed,
            None => steps.push((step, elapsed)),
        }
        result
    }

    /// Every step with its seconds.
    pub fn steps(self) -> Vec<(&'static str, f64)> {
        self.0
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
            .into_iter()
            .map(|(step, duration)| (step, duration.as_secs_f64()))
            .collect()
    }
}
