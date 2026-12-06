use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use symrs_hep::ReductionResult;

#[path = "../crates/physics/hep/tests/ibp/fixtures/graph_ibp.rs"]
mod fixtures;
use fixtures::{assert_same_reduction, symbolic_box_system};

fn main() {
    if symrs_benches::requested() {
        benchmark_multiscale_graph_box();
    }
}

fn benchmark_multiscale_graph_box() {
    let (system, targets) = symbolic_box_system();
    let (direct, direct_median) = median_run(|| system.reduce_direct(&targets).unwrap());
    let (serial, serial_median) = median_run(|| {
        system
            .reduce_modular_with_threads(&targets, &BTreeMap::new(), 2, 1)
            .unwrap()
    });
    let (parallel, parallel_median) = median_run(|| {
        system
            .reduce_modular_with_threads(&targets, &BTreeMap::new(), 2, 4)
            .unwrap()
    });
    assert_same_reduction(&serial, &direct);
    assert_same_reduction(&parallel, &serial);
    assert_eq!(serial.stats.samples, parallel.stats.samples);
    assert_eq!(serial.stats.primes, parallel.stats.primes);
    println!(
        "box Q(d,t/s): {} identities, {} columns, {} masters; median of 5: direct {:.3} ms, Zp64(1) {:.3} ms, Zp64(4) {:.3} ms; 1→4 speedup {:.2}x, direct→4 speedup {:.2}x; {} primes, {} samples",
        system.relations().len(),
        system.columns().len(),
        parallel.masters.len(),
        direct_median.as_secs_f64() * 1000.0,
        serial_median.as_secs_f64() * 1000.0,
        parallel_median.as_secs_f64() * 1000.0,
        serial_median.as_secs_f64() / parallel_median.as_secs_f64(),
        direct_median.as_secs_f64() / parallel_median.as_secs_f64(),
        parallel.stats.primes,
        parallel.stats.samples
    );
}

fn median_run(mut run: impl FnMut() -> ReductionResult) -> (ReductionResult, Duration) {
    let reference = run();
    let mut times = [Duration::ZERO; 5];
    for elapsed in &mut times {
        let start = Instant::now();
        let result = run();
        *elapsed = start.elapsed();
        assert_same_reduction(&result, &reference);
    }
    times.sort_unstable();
    (reference, times[2])
}
