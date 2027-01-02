use std::{hint::black_box, time::Instant};

use symrs::math::cert::FormalPrimitive;
use symrs_benches::integration::{Batch, suites};

fn main() {
    if symrs_benches::requested() {
        for (label, batch) in suites() {
            measure_suite(label, &batch);
        }
    }
}

fn measure_suite(label: &str, batch: &Batch) {
    const ROUNDS: usize = 80;
    let threads = std::thread::available_parallelism().unwrap().get().min(4);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();
    let expected = batch.serial();
    batch.verify(&expected);
    assert_eq!(expected, pool.install(|| batch.parallel()));
    let size = expected.len();

    let measure = |run: fn(&Batch) -> Vec<FormalPrimitive>| {
        let start = Instant::now();
        for _ in 0..ROUNDS {
            black_box(run(black_box(batch)));
        }
        (size * ROUNDS) as f64 / start.elapsed().as_secs_f64()
    };
    let mut serial_runs = [0.0; 3];
    let mut parallel_runs = [0.0; 3];
    for (serial_result, parallel_result) in serial_runs.iter_mut().zip(&mut parallel_runs) {
        *serial_result = measure(Batch::serial);
        *parallel_result = pool.install(|| measure(Batch::parallel));
    }
    serial_runs.sort_by(f64::total_cmp);
    parallel_runs.sort_by(f64::total_cmp);
    println!(
        "{label}: {size} integrals, median of 3 x {ROUNDS} batches: serial {:.0} integrals/s, Rayon ({threads} threads) {:.0} integrals/s, {:.2}x",
        serial_runs[1],
        parallel_runs[1],
        parallel_runs[1] / serial_runs[1]
    );
}
