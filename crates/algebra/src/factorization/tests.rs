use num_traits::One;

use super::*;
use crate::Expr;

fn polynomial(coefficients: &[BigRational]) -> Polynomial {
    let x = Expr::symbol("x");
    let expression = coefficients
        .iter()
        .enumerate()
        .filter(|(_, coefficient)| !coefficient.is_zero())
        .map(|(degree, coefficient)| {
            let scalar = Expr::rational(coefficient.numer().clone(), coefficient.denom().clone())
                .expect("nonzero denominator");
            if degree == 0 {
                scalar
            } else {
                Expr::mul([
                    scalar,
                    Expr::pow(x.clone(), BigInt::from(degree)).expect("nonnegative power"),
                ])
            }
        })
        .sum::<Expr>();
    Polynomial::from_expr(&expression).expect("rational polynomial")
}

fn integer_polynomial(coefficients: &[i64]) -> Polynomial {
    polynomial(
        &coefficients
            .iter()
            .map(|coefficient| BigRational::from_integer(BigInt::from(*coefficient)))
            .collect::<Vec<_>>(),
    )
}

fn complete(input: &Polynomial) -> PolynomialFactorization {
    match factor_univariate_polynomial(input).expect("no invariant failure") {
        FactorizationOutcome::Complete(factorization) => factorization,
        other => panic!("expected complete factorization, got {other:?}"),
    }
}

fn factor_coefficients(factor: &PolynomialFactor) -> Vec<BigRational> {
    let degree = factor
        .polynomial
        .terms()
        .map(|(exponents, _)| exponents.first().copied().unwrap_or(0) as usize)
        .max()
        .unwrap_or(0);
    let mut coefficients = vec![BigRational::zero(); degree + 1];
    for (exponents, coefficient) in factor.polynomial.terms() {
        coefficients[exponents.first().copied().unwrap_or(0) as usize] = coefficient.clone();
    }
    coefficients
}

#[test]
fn roots_of_unity_use_bounded_cyclotomic_factors_above_dense_input_limit() {
    let mut coefficients = vec![0; 66];
    coefficients[0] = 3;
    coefficients[65] = -3;
    let input = integer_polynomial(&coefficients);
    let factored = complete(&input);
    assert_eq!(*factored.unit(), BigRational::from_integer((-3).into()));
    let factors: Vec<_> = factored
        .factors()
        .iter()
        .map(|factor| (factor_coefficients(factor), factor.multiplicity()))
        .collect();
    assert_eq!(
        factors
            .iter()
            .map(|(coefficients, _)| coefficients.len() - 1)
            .collect::<Vec<_>>(),
        [1, 4, 12, 48]
    );
    verify_rational_reconstruction(
        &factor_coefficients(&PolynomialFactor {
            polynomial: input,
            multiplicity: 1,
        }),
        factored.unit(),
        &factors,
        FactorizationLimits::default().max_coefficient_bits,
    )
    .unwrap();
}

#[test]
fn cyclotomic_splitting_respects_the_largest_factor_degree() {
    let limits = FactorizationLimits::default();
    for (order, expected_degrees) in [(128, Some(vec![1, 1, 2, 4, 8, 16, 32, 64])), (67, None)] {
        let mut coefficients = vec![0; order + 1];
        coefficients[0] = -1;
        coefficients[order] = 1;
        let input = integer_polynomial(&coefficients);
        let outcome = factor_univariate_polynomial(&input).unwrap();
        if let Some(expected_degrees) = expected_degrees {
            let FactorizationOutcome::Complete(result) = outcome else {
                panic!("expected cyclotomic factors")
            };
            let degrees: Vec<_> = result
                .factors()
                .iter()
                .map(|factor| factor_coefficients(factor).len() - 1)
                .collect();
            assert_eq!(degrees, expected_degrees);
        } else {
            assert_eq!(
                outcome,
                FactorizationOutcome::ResourceExhausted(FactorizationResourceLimit {
                    resource: FactorizationResource::Degree,
                    limit: as_u64(limits.max_degree)
                })
            );
        }
    }
}

#[test]
fn handles_zero_constants_and_nonmonic_linear_factors() {
    assert_eq!(
        factor_univariate_polynomial(&Polynomial::zero()).expect("zero outcome"),
        FactorizationOutcome::Zero
    );
    let constant = polynomial(&[BigRational::new(BigInt::from(-7), BigInt::from(3))]);
    let factorization = complete(&constant);
    assert_eq!(
        factorization.unit(),
        &BigRational::new(BigInt::from(-7), BigInt::from(3))
    );
    assert!(factorization.factors().is_empty());

    let linear = integer_polynomial(&[-3, 2]);
    let factorization = complete(&linear);
    assert_eq!(
        factorization.unit(),
        &BigRational::from_integer(BigInt::from(2))
    );
    assert_eq!(factorization.factors().len(), 1);
    assert_eq!(factorization.factors()[0].multiplicity(), 1);
    assert_eq!(
        factor_coefficients(&factorization.factors()[0]),
        vec![
            BigRational::new(BigInt::from(-3), BigInt::from(2)),
            BigRational::one()
        ]
    );
}

#[test]
fn factors_squarefree_and_repeated_components() {
    // (x - 1)^3 (x^2 + 1)^2.
    let input = integer_polynomial(&[-1, 3, -5, 7, -7, 5, -3, 1]);
    let actual = complete(&input);
    assert_eq!(actual.unit(), &BigRational::one());
    assert_eq!(actual.factors().len(), 2);
    assert_eq!(
        factor_coefficients(&actual.factors()[0]),
        vec![
            BigRational::from_integer(BigInt::from(-1)),
            BigRational::one()
        ]
    );
    assert_eq!(actual.factors()[0].multiplicity(), 3);
    assert_eq!(
        factor_coefficients(&actual.factors()[1]),
        vec![BigRational::one(), BigRational::zero(), BigRational::one()]
    );
    assert_eq!(actual.factors()[1].multiplicity(), 2);
}

#[test]
fn retains_irreducibles_without_rational_roots() {
    // x^4 + x + 1 is irreducible modulo 2, hence irreducible over Q.
    let input = integer_polynomial(&[1, 1, 0, 0, 1]);
    let actual = complete(&input);
    assert_eq!(actual.factors().len(), 1);
    assert_eq!(
        factor_coefficients(&actual.factors()[0]),
        vec![
            BigRational::one(),
            BigRational::one(),
            BigRational::zero(),
            BigRational::zero(),
            BigRational::one()
        ]
    );
}

#[test]
fn factors_products_of_several_irreducibles_in_canonical_order() {
    // (x^2 + 1)(x^2 + x + 1)(x^3 + x + 1).
    let input = integer_polynomial(&[1, 2, 3, 4, 3, 3, 1, 1]);
    let actual = complete(&input);
    assert_eq!(actual.factors().len(), 3);
    assert_eq!(
        actual
            .factors()
            .iter()
            .map(PolynomialFactor::multiplicity)
            .collect::<Vec<_>>(),
        vec![1, 1, 1]
    );
    assert_eq!(
        actual
            .factors()
            .iter()
            .map(|factor| factor_coefficients(factor).len() - 1)
            .collect::<Vec<_>>(),
        vec![2, 2, 3]
    );
    assert_eq!(
        factor_coefficients(&actual.factors()[0]),
        vec![BigRational::one(), BigRational::zero(), BigRational::one()]
    );
}

#[test]
fn supports_large_integer_and_rational_coefficients() {
    let large = BigInt::one() << 120_usize;
    let integer = polynomial(&[
        BigRational::from_integer(BigInt::from(3)),
        BigRational::from_integer(large),
        BigRational::one(),
    ]);
    assert_eq!(complete(&integer).factors().len(), 1);

    let rational = polynomial(&[
        BigRational::new(BigInt::from(3), BigInt::from(5)),
        BigRational::new(BigInt::from(7), BigInt::from(11)),
        BigRational::new(BigInt::from(2), BigInt::from(3)),
    ]);
    let actual = complete(&rational);
    assert_eq!(
        actual.unit(),
        &BigRational::new(BigInt::from(2), BigInt::from(3))
    );
    assert_eq!(actual.factors().len(), 1);
}

#[test]
fn factors_rational_nonmonic_polynomials_and_ignores_unused_variables() {
    let rational = polynomial(&[
        BigRational::new(BigInt::from(1), BigInt::from(7)),
        BigRational::new(BigInt::from(3), BigInt::from(7)),
        BigRational::new(BigInt::from(5), BigInt::from(7)),
        BigRational::new(BigInt::from(6), BigInt::from(7)),
    ]);
    let actual = complete(&rational);
    assert_eq!(
        actual.unit(),
        &BigRational::new(BigInt::from(6), BigInt::from(7))
    );
    assert_eq!(actual.factors().len(), 2);
    assert_eq!(
        factor_coefficients(&actual.factors()[0]),
        vec![
            BigRational::new(BigInt::from(1), BigInt::from(2)),
            BigRational::one()
        ]
    );
    assert_eq!(
        factor_coefficients(&actual.factors()[1]),
        vec![
            BigRational::new(BigInt::from(1), BigInt::from(3)),
            BigRational::new(BigInt::from(1), BigInt::from(3)),
            BigRational::one(),
        ]
    );

    let x = Polynomial::from_expr(&Expr::symbol("x")).expect("x polynomial");
    let y = Polynomial::from_expr(&Expr::symbol("y")).expect("y polynomial");
    let cancelled_variable = x + &y - y;
    assert_eq!(cancelled_variable.variables().len(), 2);
    assert_eq!(complete(&cancelled_variable).factors().len(), 1);
}

#[test]
fn distinguishes_unsupported_and_resource_exhausted_inputs() {
    let multivariate = Polynomial::from_expr(&Expr::mul([Expr::symbol("x"), Expr::symbol("y")]))
        .expect("multivariate polynomial");
    assert_eq!(
        factor_univariate_polynomial(&multivariate).expect("unsupported status"),
        FactorizationOutcome::Unsupported(FactorizationUnsupported::MultipleVariables)
    );
    let input = integer_polynomial(&[1, 0, 1]);
    let limited = factor_univariate_polynomial_with_limits(
        &input,
        FactorizationLimits {
            max_degree: 1,
            ..FactorizationLimits::default()
        },
    )
    .expect("resource status");
    assert!(matches!(
        limited,
        FactorizationOutcome::ResourceExhausted(FactorizationResourceLimit {
            resource: FactorizationResource::Degree,
            limit: 1,
        })
    ));
}

#[test]
fn reuses_a_full_width_prime_partition_under_a_single_candidate_budget() {
    let input = integer_polynomial(&[-2, -1, -1, -1, 1]);
    let primes = PrimePool::new(&[18_446_744_073_709_551_557]).unwrap();
    let limits = FactorizationLimits {
        max_prime_candidates: 1,
        ..FactorizationLimits::default()
    };
    let FactorizationOutcome::Complete(result) =
        factor_univariate_polynomial_with_primes(&input, limits, &primes).unwrap()
    else {
        panic!("a single square-free image should certify all factors");
    };
    let factors = result
        .factors()
        .iter()
        .map(|factor| factor.polynomial().clone())
        .collect::<Vec<_>>();
    assert_eq!(
        factors,
        [
            integer_polynomial(&[-2, 1]),
            integer_polynomial(&[1, 1]),
            integer_polynomial(&[1, 0, 1]),
        ]
    );
}

#[test]
fn skips_unlucky_prime_and_never_claims_incomplete_recombination() {
    let input = integer_polynomial(&[1, 0, 1]);
    let mut work = Work::default();
    let primes = PrimePool::new(&[2, 3]).unwrap();
    let actual = factor_with_fields(
        &input,
        FactorizationLimits::default(),
        &mut work,
        |_| primes.fields(),
        || primes.fields().next(),
    )
    .expect("factorization");
    assert!(matches!(actual, FactorizationOutcome::Complete(_)));
    assert_eq!(work.prime_candidates, 2);

    let many_factors = integer_polynomial(&[-1, 0, 0, 0, 1]);
    let limited = factor_univariate_polynomial_with_limits(
        &many_factors,
        FactorizationLimits {
            max_recombination_subsets: 1,
            ..FactorizationLimits::default()
        },
    )
    .expect("resource status");
    assert!(matches!(
        limited,
        FactorizationOutcome::ResourceExhausted(FactorizationResourceLimit {
            resource: FactorizationResource::RecombinationSubsets,
            limit: 1,
        })
    ));

    let prime_limited = factor_univariate_polynomial_with_limits(
        &integer_polynomial(&[2, 1, 3, 1, 1]),
        FactorizationLimits {
            max_prime_candidates: 0,
            ..FactorizationLimits::default()
        },
    )
    .expect("prime budget status");
    assert!(matches!(
        prime_limited,
        FactorizationOutcome::ResourceExhausted(FactorizationResourceLimit {
            resource: FactorizationResource::PrimeCandidates,
            limit: 0,
        })
    ));

    let lift_limited = factor_univariate_polynomial_with_limits(
        &integer_polynomial(&[2, 1, 3, 1, 1]),
        FactorizationLimits {
            max_lift_modulus_bits: 2,
            ..FactorizationLimits::default()
        },
    )
    .expect("lift budget status");
    assert!(matches!(
        lift_limited,
        FactorizationOutcome::ResourceExhausted(FactorizationResourceLimit {
            resource: FactorizationResource::LiftModulusBits,
            limit: 2,
        })
    ));
}
