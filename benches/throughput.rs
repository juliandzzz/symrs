#[path = "../crates/integrate/tests/corpus/mod.rs"]
mod corpus;

use std::{hint::black_box, time::Instant};

use symrs_core::{Expr, Symbol};
use symrs_integrate::{IntegrateOptions, IntegrateOutcome, integrate_batch};

fn main() {
    if symrs_benches::requested() {
        measure_suite("Textbook", &corpus::cases());
        measure_suite("RUBI chapters", &corpus::rubi_cases());
    }
}

fn measure_suite(label: &str, examples: &[(String, Expr)]) {
    const SIZE: usize = 100;
    const ROUNDS: usize = 80;
    let x = Symbol::new("x");
    let batch: Vec<_> = (0..SIZE)
        .map(|index| (&examples[index * examples.len() / SIZE].1, &x))
        .collect();
    let threads = std::thread::available_parallelism().unwrap().get().min(4);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();
    let serial = IntegrateOptions::default().with_parallel_threshold(usize::MAX);
    let parallel = IntegrateOptions::default().with_parallel_threshold(1);
    let expected = integrate_batch(&batch, &serial);
    assert!(
        expected
            .iter()
            .all(|r| matches!(r.as_ref().unwrap().outcome(), IntegrateOutcome::Solved(_)))
    );
    assert_eq!(
        expected,
        pool.install(|| integrate_batch(&batch, &parallel))
    );

    let measure = |batch: &[(&Expr, &Symbol)], options: &IntegrateOptions| {
        let start = Instant::now();
        for _ in 0..ROUNDS {
            black_box(integrate_batch(black_box(batch), options));
        }
        (SIZE * ROUNDS) as f64 / start.elapsed().as_secs_f64()
    };
    let mut serial_runs = [0.0; 3];
    let mut parallel_runs = [0.0; 3];
    for (serial_result, parallel_result) in serial_runs.iter_mut().zip(&mut parallel_runs) {
        *serial_result = measure(&batch, &serial);
        *parallel_result = pool.install(|| measure(&batch, &parallel));
    }
    serial_runs.sort_by(f64::total_cmp);
    parallel_runs.sort_by(f64::total_cmp);
    println!(
        "{label}: {SIZE} integrals, median of 3 x {ROUNDS} batches: serial {:.0} integrals/s, Rayon ({threads} threads) {:.0} integrals/s, {:.2}x",
        serial_runs[1],
        parallel_runs[1],
        parallel_runs[1] / serial_runs[1]
    );
}
