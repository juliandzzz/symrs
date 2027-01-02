//! Exact log-exp limits and symbolic-center expansion timings.

use std::hint::black_box;
use std::time::Instant;

use symrs::math::{
    GeneralLimitOutcome, LimitLimits, LimitTarget, LimitValue, limit_at, symbolic_taylor_series,
};
use symrs::{Expr, Symbol};

fn main() {
    if !symrs_benches::requested() {
        return;
    }
    let x = Expr::symbol("x");
    let v = Symbol::new("x");
    let exp = |u| Expr::apply("exp", [u]);
    let log = |u| Expr::apply("log", [u]);
    let inv = Expr::pow(x.clone(), -1).unwrap();
    let tiny = exp(-x.clone());
    let cases = [
        exp(&x + &tiny) - exp(x.clone()),
        exp(&inv + &tiny) - exp(inv.clone()),
        log(log(&x * exp(&x * exp(x.clone())) + Expr::integer(1)))
            - exp(exp(log(log(x.clone())) + inv)),
        Expr::apply("ln_gamma", [x.clone()]),
        Expr::apply("Ei", [x.clone()]),
    ];
    for case in cases {
        let run = || {
            limit_at(
                black_box(&case),
                &v,
                LimitTarget::PositiveInfinity,
                LimitLimits::default(),
            )
            .unwrap()
        };
        let GeneralLimitOutcome::Certified(result) = run() else {
            panic!("inconclusive benchmark case: {case}")
        };
        assert!(!matches!(result.value, LimitValue::Divergent));
        measure(&format!("{case} -> {:?}", result.value), 50, || {
            black_box(run());
        });
    }
    let source = exp(x);
    let center = Expr::symbol("a");
    for order in [64, 256, 1025] {
        measure(&format!("exp(x) at a through order {order}"), 1, || {
            let series = symbolic_taylor_series(black_box(&source), &v, &center, order).unwrap();
            assert_eq!(black_box(series.terms()).len(), order + 1);
        });
    }
}

fn measure(name: &str, iterations: u128, run: impl Fn()) {
    let mut samples = [0; 7];
    for ns in &mut samples {
        let start = Instant::now();
        for _ in 0..iterations {
            run();
        }
        *ns = start.elapsed().as_nanos() / iterations;
    }
    samples.sort_unstable();
    println!("{name} median ns/query: {} ({samples:?})", samples[3]);
}
