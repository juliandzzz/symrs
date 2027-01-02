//! Shared helpers for standalone SymRS workspace benchmarks.

pub mod integration;

/// Returns `true` when invoked via `cargo bench` (which supplies `--bench`).
///
/// Harness-free benchmark targets may also be executed by `cargo test --all-targets`
/// without `--bench`; gating on this helper skips expensive timed loops during tests.
#[must_use]
pub fn requested() -> bool {
    std::env::args_os().skip(1).any(|arg| arg == "--bench")
}
