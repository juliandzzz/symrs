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
        benchmark_specialization();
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

// A repeated solve is the baseline; the comprehensive route includes partition
// construction in each sample. Both return all specialized monic rows.
fn benchmark_specialization() {
    use num_rational::BigRational;
    use std::collections::HashMap;
    use symrs_algebra::parametric::cgs::comprehensive_groebner_system;
    use symrs_algebra::{Polynomial, RationalFunction, Symbol};

    let vars = [Symbol::new("x"), Symbol::new("y")];
    let params = [Symbol::new("a"), Symbol::new("b")];
    let generators = ["x^2+y^2-1", "a*x-b"]
        .map(|s| Polynomial::from_expr(&symrs::parse_expr(s).unwrap()).unwrap());
    let points = (-4..=4)
        .flat_map(|a| (-4..=4).map(move |b| [a, b]))
        .map(|p| {
            params
                .iter()
                .cloned()
                .zip(p.map(|v| BigRational::from_integer(v.into())))
                .collect::<HashMap<_, _>>()
        })
        .collect::<Vec<_>>();
    let direct = || {
        points
            .iter()
            .map(|point| {
                let map = point
                    .iter()
                    .map(|(v, c)| (v.clone(), RationalFunction::from_rational(c.clone())))
                    .collect();
                let fiber = generators.iter().map(|p| {
                    RationalFunction::from_polynomial(p.clone())
                        .substitute(&map)
                        .unwrap()
                        .to_polynomial()
                        .unwrap()
                });
                GroebnerBasis::compute(fiber)
                    .unwrap()
                    .cloned_polynomials_where(|_| true)
            })
            .collect::<Vec<_>>()
    };
    let comprehensive = || {
        let cells = comprehensive_groebner_system(&generators, &vars, &params).unwrap();
        points
            .iter()
            .map(|point| {
                cells
                    .iter()
                    .find_map(|c| c.specialize(point).unwrap())
                    .unwrap()
            })
            .collect::<Vec<_>>()
    };
    for (a, b) in direct().iter().zip(comprehensive()) {
        assert_eq!(a.len(), b.len());
        assert!(a.iter().all(|row| b.contains(row)));
    }
    println!(
        "Circle/line, 81 fibers, direct F4: {:.3?}; CGS incl. build: {:.3?} (7-sample medians)",
        median_time(direct),
        median_time(comprehensive)
    );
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
