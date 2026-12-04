//! Median LLL reduction time over deterministic batches; certification is untimed.

use std::{hint::black_box, time::Instant};

use symrs_crypto::lattice::{LatticeBasis, LllDelta};

const CASES: usize = 25;
const SAMPLES: usize = 5;

fn main() {
    // Cargo supplies --bench; test --all-targets can run harness-free targets without it.
    if !std::env::args_os().skip(1).any(|arg| arg == "--bench") {
        return;
    }
    println!(
        "LLL reduction (median of {SAMPLES} batches of {CASES}; excludes setup and verification)"
    );
    let delta = LllDelta::default();
    for rank in [4, 6, 8, 12, 16] {
        let mut state = rank as u64;
        let inputs: Vec<_> = (0..CASES)
            .map(|_| integer_lattice(rank, &mut state))
            .collect();
        let mut durations = [std::time::Duration::ZERO; SAMPLES];
        let mut reductions = Vec::with_capacity(CASES);
        for duration in &mut durations {
            let start = Instant::now();
            reductions.extend(inputs.iter().map(|basis| black_box(basis).lll().unwrap()));
            *duration = start.elapsed();
            for (input, reduction) in inputs.iter().zip(reductions.drain(..)) {
                assert!(reduction.verify_lll(input, &delta));
            }
        }
        durations.sort_unstable();
        let milliseconds = durations[SAMPLES / 2].as_secs_f64() * 1_000.0;
        println!(
            "dimension {rank:2}: {milliseconds:8.3} ms/batch  ({:.1} µs/basis)",
            milliseconds * 1_000.0 / CASES as f64
        );
    }
}

fn integer_lattice(rank: usize, state: &mut u64) -> LatticeBasis {
    let rows = (0..rank)
        .map(|_| {
            (0..rank)
                .map(|_| {
                    *state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1);
                    (((*state >> 32) % 2_001) as i64 - 1_000).into()
                })
                .collect()
        })
        .collect();
    LatticeBasis::new(rows).unwrap()
}
