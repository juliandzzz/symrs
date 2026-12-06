use std::{
    hint::black_box,
    time::{Duration, Instant},
};

use symrs_algebra::multivariate_factorization::{
    MultivariateFactorizationOutcome, factor_multivariate_polynomial,
};
use symrs_algebra::{FactorizationOutcome, GroebnerBasis, factor_univariate_polynomial};

#[path = "../crates/algebra/tests/fixtures/factor_groebner.rs"]
mod fixtures;

use fixtures::{cyclic_4, degree_24_product, katsura, three_variable_product};

fn main() {
    if symrs_benches::requested() {
        benchmark_factor_and_groebner();
    }
}

fn benchmark_factor_and_groebner() {
    let (univariate, _) = degree_24_product();
    let time = median_time(|| {
        let result = factor_univariate_polynomial(black_box(&univariate)).unwrap();
        assert!(matches!(result, FactorizationOutcome::Complete(_)));
        result
    });
    println!("Univariate factorization (degree 24): {time:.3?} median (7 samples)");
    let (multivariate, _) = three_variable_product();
    let time = median_time(|| {
        let result = factor_multivariate_polynomial(black_box(&multivariate)).unwrap();
        assert!(matches!(
            result,
            MultivariateFactorizationOutcome::Complete(_)
        ));
        result
    });
    println!("Multivariate factorization (3 variables): {time:.3?} median (7 samples)");
    for (name, generators) in [("Cyclic-4", cyclic_4()), ("Katsura-4", katsura(4))] {
        let time =
            median_time(|| GroebnerBasis::compute(black_box(generators.iter().cloned())).unwrap());
        println!("Gröbner basis ({name}): {time:.3?} median (7 samples)");
    }
}

fn median_time<T>(mut run: impl FnMut() -> T) -> Duration {
    black_box(run());
    let mut times = [Duration::ZERO; 7];
    for sample in &mut times {
        let start = Instant::now();
        let result = black_box(run());
        *sample = start.elapsed();
        drop(result);
    }
    times.sort_unstable();
    times[times.len() / 2]
}
