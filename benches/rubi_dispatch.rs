use std::{hint::black_box, time::Instant};

#[path = "../crates/integrate/tests/fixtures/rubi_dispatch.rs"]
mod fixture;

use fixture::{RULE_COUNT, SCALE_RULES, SCALE_TREE, probes};

fn main() {
    if symrs_benches::requested() {
        dispatch_scale_benchmark();
        static_decision_tree_dispatch_latency();
    }
}

fn dispatch_scale_benchmark() {
    let inputs = probes();
    let iters = 10_000;
    for (input, shape, exponent, heads) in inputs {
        let count = SCALE_TREE.candidates(&input).count();
        let started = Instant::now();
        for _ in 0..iters {
            black_box(SCALE_TREE.candidates(black_box(&input)).count());
        }
        let indexed = started.elapsed() / iters;
        let started = Instant::now();
        for _ in 0..iters {
            let (shape, exponent, heads) = black_box((shape, exponent, heads));
            black_box(
                black_box(&SCALE_RULES)
                    .iter()
                    .filter(|rule| rule.key.admits(shape, exponent, heads))
                    .count(),
            );
        }
        let flat = started.elapsed() / iters;
        eprintln!("{input}: {count}/{RULE_COUNT} candidates; indexed {indexed:?}, flat {flat:?}");
    }
}

fn static_decision_tree_dispatch_latency() {
    use symrs::math::parse_mathematica;
    use symrs_integrate::rubi_ir::BENCHMARK_DECISION_TREE;

    let inputs: Vec<_> = [
        "x",
        "x^3/(1+2*x^4)",
        "ArcSinh[3*x]^2",
        "2*Sin[x]*Exp[x]",
        "Log[1+x^2]/(2+x)",
        "ExpIntegralEi[2*x]",
    ]
    .into_iter()
    .map(|source| parse_mathematica(source).unwrap())
    .collect();
    for input in &inputs {
        assert!(BENCHMARK_DECISION_TREE.candidates(input).next().is_some());
    }
    const ROUNDS: usize = 20_000;
    let start = Instant::now();
    for _ in 0..ROUNDS {
        for input in &inputs {
            black_box(BENCHMARK_DECISION_TREE.candidates(black_box(input)).next());
        }
    }
    println!(
        "static RUBI decision tree: {:.2} µs to first candidate",
        start.elapsed().as_secs_f64() * 1.0e6 / (ROUNDS * inputs.len()) as f64
    );
}
