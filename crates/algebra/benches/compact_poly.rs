//! Standalone CompactPoly timings with exact verification outside each timed sample.

use std::{
    fmt::Debug,
    hint::black_box,
    time::{Duration, Instant},
};

use num_traits::One;
use symrs_algebra::{CompactPoly, Expr, Polynomial, PolynomialError};

mod support;

const SAMPLES: usize = 5;

fn main() {
    if support::requested() {
        eprintln!("CompactPoly benchmark (median wall-clock of {SAMPLES} samples)");
        benchmark_dense_multiply();
        benchmark_sparse_arithmetic();
        benchmark_gcd();
    }
}

fn benchmark_dense_multiply() {
    let base = Expr::add([
        Expr::integer(1),
        Expr::symbol("x"),
        Expr::symbol("y"),
        Expr::symbol("z"),
        Expr::symbol("t"),
    ]);
    let f = power(base.clone(), 8);
    let plus_one = Expr::add([f.clone(), Expr::integer(1)]);
    let product = Expr::add([power(base, 16), f.clone()]);
    benchmark(
        "Fateman dense multiply f*(f+1)",
        &compact(&f),
        &compact(&plus_one),
        CompactPoly::mul,
        &compact(&product),
    );
}

fn benchmark_sparse_arithmetic() {
    let g = Expr::add([
        Expr::integer(1),
        Expr::symbol("x"),
        Expr::symbol("y"),
        Expr::mul([Expr::integer(2), power(Expr::symbol("z"), 2)]),
        Expr::mul([Expr::integer(3), power(Expr::symbol("t"), 3)]),
        Expr::mul([Expr::integer(5), power(Expr::symbol("u"), 5)]),
    ]);
    let f = compact(&power(g.clone(), 6));
    let product = compact(&power(g.clone(), 7));
    let g = compact(&g);

    benchmark(
        "Monagan–Pearce sparse multiply f*g",
        &f,
        &g,
        CompactPoly::mul,
        &product,
    );
    benchmark(
        "Monagan–Pearce sparse exact division (f*g)/g",
        &product,
        &g,
        CompactPoly::div_exact,
        &Some(f),
    );
}

fn benchmark_gcd() {
    let g = Expr::add([
        Expr::integer(1),
        Expr::symbol("w"),
        Expr::symbol("x"),
        Expr::symbol("y"),
        Expr::symbol("z"),
        Expr::mul([Expr::symbol("w"), Expr::symbol("x")]),
    ]);
    // The primitive cofactors depend on disjoint variables, so the GCD is exactly g.
    let a = Expr::add([
        Expr::integer(2),
        Expr::symbol("w"),
        Expr::mul([Expr::integer(2), Expr::symbol("x")]),
    ]);
    let b = Expr::add([
        Expr::integer(3),
        Expr::symbol("y"),
        Expr::mul([Expr::integer(2), Expr::symbol("z")]),
    ]);
    benchmark(
        "4-var mixed quadratic Zp64 GCD",
        &compact(&Expr::mul([g.clone(), a])),
        &compact(&Expr::mul([g.clone(), b])),
        CompactPoly::gcd_zp64,
        &compact(&g),
    );
}

fn benchmark<T: Debug + PartialEq>(
    name: &str,
    left: &CompactPoly,
    right: &CompactPoly,
    operation: impl Fn(&CompactPoly, &CompactPoly) -> Result<T, PolynomialError>,
    expected: &T,
) {
    let mut times = [Duration::ZERO; SAMPLES];
    for time in &mut times {
        let start = Instant::now();
        let result = black_box(operation(black_box(left), black_box(right)));
        *time = start.elapsed();
        assert_eq!(
            &result.expect("benchmark exponents fit"),
            expected,
            "{name}"
        );
    }
    times.sort_unstable();
    eprintln!(
        "{name}: {} ns (left_terms={}, right_terms={})",
        times[SAMPLES / 2].as_nanos(),
        left.term_count(),
        right.term_count(),
    );
}

fn compact(expr: &Expr) -> CompactPoly {
    let p = Polynomial::from_expr(expr).expect("benchmark input is a polynomial");
    let (compact, scale) = CompactPoly::from_polynomial(&p);
    assert!(scale.is_one(), "benchmark inputs have integer coefficients");
    compact
}

fn power(base: Expr, exponent: u32) -> Expr {
    Expr::pow(base, exponent).expect("benchmark exponent is a positive integer")
}
