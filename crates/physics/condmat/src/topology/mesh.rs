use rayon::prelude::*;

/// Preserve both site ordering and the first failing site across thread counts.
pub(super) fn ordered_map<T: Send, E: Send>(
    count: usize,
    f: impl Fn(usize) -> Result<T, E> + Sync,
) -> Result<Vec<T>, E> {
    if count < 256 {
        return (0..count).map(f).collect();
    }
    let cancellation = symrs_core::ActiveCancellation::snapshot();
    let values: Vec<_> = (0..count)
        .into_par_iter()
        .map(|i| cancellation.enter(|| f(i)))
        .collect();
    values.into_iter().collect()
}
