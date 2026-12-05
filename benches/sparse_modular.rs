use std::time::Instant;

use symrs_algebra::{SparseRationalFunctionMatrix, solve_sparse_rational_modular};

#[path = "../crates/algebra/tests/fixtures/sparse_modular.rs"]
mod fixtures;

fn main() {
    if symrs_benches::requested() {
        compare_ibp_solves(24, 7);
        compare_ibp_solves(192, 7);
    }
}

fn compare_ibp_solves(size: usize, repeats: usize) {
    let (matrix, rhs, expected) = fixtures::ibp_system(size);
    let direct_rhs = SparseRationalFunctionMatrix::from_triplets(
        size,
        1,
        rhs.iter().enumerate().map(|(i, b)| (i, 0, b.clone())),
    )
    .unwrap();

    let mut modular_times = Vec::with_capacity(repeats);
    let mut direct_times = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        let start = Instant::now();
        let modular = solve_sparse_rational_modular(&matrix, &rhs).unwrap();
        modular_times.push(start.elapsed());
        let start = Instant::now();
        let direct = matrix.solve(&direct_rhs).unwrap();
        direct_times.push(start.elapsed());
        assert_eq!(modular, expected);
        for (i, entry) in modular.iter().enumerate() {
            assert_eq!(direct.get(i, 0), Some(entry));
        }
    }
    modular_times.sort_unstable();
    direct_times.sort_unstable();
    let (modular_time, direct_time) = (modular_times[repeats / 2], direct_times[repeats / 2]);
    eprintln!(
        "{size}x{size}, {} nonzeros, median of {repeats}: modular {modular_time:?}, direct {direct_time:?}, {:.2}x speedup",
        matrix.nonzeros(),
        direct_time.as_secs_f64() / modular_time.as_secs_f64()
    );
}
