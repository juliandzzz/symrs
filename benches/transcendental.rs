//! Exact equation solving with periodic images and branch guards.

use std::hint::black_box;
use std::time::Instant;

use num_rational::BigRational;
use symrs::math::transcendental_solver::{
    SetDomain,
    fewnomials::{FewnomialTerm, isolate_fewnomial_roots},
    solve_transcendental, solveset,
    system::solve_triangular_system,
};
use symrs::{Expr, Symbol};
use symrs_algebra::{BinaryPrecision, ball::RealBall};

fn main() {
    if !symrs_benches::requested() {
        return;
    }
    let x = Symbol::new("x");
    let arg = Expr::symbol("x");
    let exp = Expr::apply("exp", [arg.clone()]);
    let equations = [
        &exp - Expr::integer(2),
        &arg * &exp - Expr::integer(1),
        Expr::apply("sin", [arg.clone()]) - Expr::rational(1, 2).unwrap(),
        Expr::apply("log", [arg]) - Expr::integer(2),
    ];
    measure("real", 100, || {
        for eq in &equations {
            black_box(solve_transcendental(black_box(eq), &x).unwrap());
        }
    });
    measure("complex", 100, || {
        for eq in &equations {
            black_box(solveset(black_box(eq), &x, SetDomain::Complex).unwrap());
        }
    });
    let y = Expr::symbol("y");
    let system = [exp - &y, &y * &y - 3 * &y + 2];
    let vars = [x, Symbol::new("y")];
    measure("triangular", 100, || {
        black_box(solve_triangular_system(black_box(&system), &vars, SetDomain::Complex).unwrap());
    });
    let q = |n: i64| BigRational::from_integer(n.into());
    let interval = RealBall::from_bounds(q(0), q(4), BinaryPrecision::new(96).unwrap()).unwrap();
    let delta = BigRational::new(1.into(), 1_000_000_000.into());
    let terms = [
        FewnomialTerm::univariate(q(4), q(1), q(-1)),
        FewnomialTerm::univariate(q(-1), q(0), q(0)),
    ];
    measure("fewnomial (two roots)", 1, || {
        let result = isolate_fewnomial_roots(black_box(&terms), &interval, &delta).unwrap();
        assert_eq!(black_box(result.root_count()), Some(2));
    });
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
    println!("{name} median ns/batch: {} ({samples:?})", samples[3]);
}
