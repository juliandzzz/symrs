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
fn high_rank_recombination_restores_rational_content_and_multiplicity() {
    // 103 = 1 mod 17, so x Φ₁₇ splits into 17 distinct linear factors.
    let x = integer_polynomial(&[0, 1]);
    let phi = integer_polynomial(&[1; 17]);
    let component = x.mul(&phi).unwrap();
    let unit = BigRational::new((-3).into(), 7.into());
    let input = component
        .mul(&component)
        .unwrap()
        .mul(&polynomial(std::slice::from_ref(&unit)))
        .unwrap();
    let field = PrimePool::new(&[103]).unwrap();
    let limits = FactorizationLimits::unbounded()
        .with_max_prime_candidates(1)
        .with_max_recombination_subsets(17);
    let FactorizationOutcome::Complete(result) =
        factor_univariate_polynomial_with_primes(&input, limits, &field).unwrap()
    else {
        panic!("the lifted partition must certify both rational factors");
    };
    assert_eq!(result.unit(), &unit);
    assert_eq!(result.factors().len(), 2);
    for (factor, expected) in result.factors().iter().zip([x, phi]) {
        assert_eq!(factor.multiplicity(), 2);
        assert_eq!(factor.polynomial(), &expected);
    }
    let limited = limits.with_max_lift_modulus_bits(16);
    assert!(matches!(
        factor_univariate_polynomial_with_primes(&input, limited, &field).unwrap(),
        FactorizationOutcome::ResourceExhausted(FactorizationResourceLimit {
            resource: FactorizationResource::LiftModulusBits,
            limit: 16,
        })
    ));
}

#[test]
fn extreme_sparse_degrees_do_not_force_dense_allocation() {
    for constant in [-1, 1, 2] {
        let input = Polynomial {
            variables: vec![Symbol::new("x")],
            terms: BTreeMap::from([
                (
                    Monomial(Box::new([0])),
                    BigRational::from_integer(constant.into()),
                ),
                (Monomial(Box::new([u32::MAX])), BigRational::one()),
            ]),
        };
        assert!(matches!(
            factor_univariate_polynomial_with_limits(&input, FactorizationLimits::unbounded()),
            Ok(FactorizationOutcome::ResourceExhausted(
                FactorizationResourceLimit {
                    resource: FactorizationResource::Degree,
                    ..
                }
            ))
        ));
    }
}

#[test]
fn larger_degrees_and_uncached_prime_trials_are_honored() {
    let mut coefficients = vec![0; 264];
    coefficients[0] = -1;
    coefficients[263] = 1;
    let input = integer_polynomial(&coefficients);
    let result = complete(&input);
    assert_eq!(result.factors().len(), 2);
    assert_eq!(factor_coefficients(&result.factors()[1]).len(), 263);

    // All cached primes give a repeated root. One more trial suffices.
    let root: BigInt = FACTOR_PRIMES.into_iter().map(BigInt::from).product();
    let input = polynomial(&[
        BigRational::from_integer(-(&root * &root)),
        BigRational::zero(),
        BigRational::one(),
    ]);
    let limits = FactorizationLimits::unbounded().with_max_prime_candidates(FACTOR_PRIMES.len());
    assert!(matches!(
        factor_univariate_polynomial_with_limits(&input, limits),
        Ok(FactorizationOutcome::ResourceExhausted(
            FactorizationResourceLimit {
                resource: FactorizationResource::PrimeCandidates,
                ..
            }
        ))
    ));
    for limits in [
        limits.with_max_prime_candidates(FACTOR_PRIMES.len() + 1),
        FactorizationLimits::unbounded(),
    ] {
        let FactorizationOutcome::Complete(result) =
            factor_univariate_polynomial_with_limits(&input, limits).unwrap()
        else {
            panic!("expected a square-free image after the cached primes");
        };
        assert_eq!(result.factors().len(), 2);
        assert_eq!(
            factor_coefficients(&result.factors()[0])[0],
            BigRational::from_integer(-root.clone())
        );
    }
}

#[test]
fn cancellation_is_distinct_from_factorization_exhaustion() {
    let input = integer_polynomial(&[1, 0, 1]);
    let token = symrs_core::CancellationToken::new();
    token.cancel();
    let result = symrs_core::with_cancellation(&token, || {
        factor_univariate_polynomial_with_limits(&input, FactorizationLimits::unbounded())
    });
    assert_eq!(
        result,
        Err(FactorizationError::Cancelled(
            symrs_core::Cancelled::requested()
        ))
    );
}

#[test]
fn roots_of_unity_use_bounded_cyclotomic_factors() {
    let mut coefficients = vec![0; 261];
    coefficients[0] = 3;
    coefficients[260] = -3;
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
        [1, 1, 2, 4, 4, 8, 12, 12, 24, 48, 48, 96]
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
fn positive_binomials_factor_without_modular_splitting() {
    for (n, degrees) in [
        (257, vec![1, 256]),
        (1024, vec![1024]),
        (1025, vec![1, 4, 20, 40, 160, 800]),
    ] {
        let mut coefficients = vec![BigRational::zero(); n + 1];
        let unit = if n == 257 {
            BigRational::new((-3).into(), 2.into())
        } else {
            BigRational::one()
        };
        coefficients[0] = unit.clone();
        coefficients[n] = unit.clone();
        let input = polynomial(&coefficients);
        let limits = FactorizationLimits::unbounded()
            .with_max_prime_candidates(0)
            .with_max_degree(*degrees.last().unwrap())
            .with_max_factorization_nodes(degrees.len());
        let FactorizationOutcome::Complete(result) =
            factor_univariate_polynomial_with_limits(&input, limits).unwrap()
        else {
            panic!("expected cyclotomic splitting for n = {n}");
        };
        assert_eq!(result.unit(), &unit);
        let factors: Vec<_> = result
            .factors()
            .iter()
            .map(|f| (factor_coefficients(f), f.multiplicity()))
            .collect();
        assert_eq!(
            factors.iter().map(|(f, _)| f.len() - 1).collect::<Vec<_>>(),
            degrees
        );
        verify_rational_reconstruction(&coefficients, &unit, &factors, limits.max_coefficient_bits)
            .unwrap();
    }
}

#[test]
fn positive_binomials_enforce_cyclotomic_limits() {
    let mut coefficients = vec![0; 259];
    coefficients[0] = 3;
    coefficients[258] = 3;
    let input = integer_polynomial(&coefficients);
    let limits = FactorizationLimits::unbounded();
    for (budget, resource) in [
        (limits.with_max_degree(167), FactorizationResource::Degree),
        (
            limits.with_max_coefficient_bits(1),
            FactorizationResource::CoefficientBits,
        ),
        (
            limits.with_max_factorization_nodes(3),
            FactorizationResource::FactorizationNodes,
        ),
    ] {
        assert!(matches!(
            factor_univariate_polynomial_with_limits(&input, budget).unwrap(),
            FactorizationOutcome::ResourceExhausted(limit) if limit.resource == resource
        ));
    }
}

#[test]
fn cyclotomic_splitting_respects_the_largest_factor_degree() {
    let limits = FactorizationLimits::default().with_max_degree(256);
    for (order, expected_degrees) in [
        (512, Some(vec![1, 1, 2, 4, 8, 16, 32, 64, 128, 256])),
        (263, None),
    ] {
        let mut coefficients = vec![0; order + 1];
        coefficients[0] = -1;
        coefficients[order] = 1;
        let input = integer_polynomial(&coefficients);
        let outcome = factor_univariate_polynomial_with_limits(&input, limits).unwrap();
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
fn default_prime_budget_reaches_trace_splitting_after_an_unlucky_large_prime() {
    // The cubics coincide at the first prime, but give the two irreducible
    // cubics over F₂. Characteristic two requires deterministic trace splitting.
    let p = i64::try_from(FACTOR_PRIMES[0]).unwrap();
    let a = integer_polynomial(&[1, 1, 0, 1]);
    let b = integer_polynomial(&[1, 1 - p, p, 1]);
    let input = a.mul(&b).unwrap();
    let limits = FactorizationLimits {
        max_factorization_nodes: 2,
        ..Default::default()
    };
    let mut work = Work::default();
    let FactorizationOutcome::Complete(result) = factor_with_fields(
        &input,
        limits,
        &mut work,
        |_| default_fields(false),
        large_prime_fields(limits.max_prime_candidates),
    )
    .unwrap() else {
        panic!("expected a trace split")
    };
    assert_eq!(
        default_fields(false)
            .nth(work.prime_candidates - 1)
            .unwrap()
            .characteristic(),
        2
    );
    assert_eq!(work.factorization_nodes, 2);
    assert_eq!(result.factors().len(), 2);
    for expected in [a, b] {
        assert!(
            result
                .factors()
                .iter()
                .any(|factor| factor.polynomial() == &expected)
        );
    }
    assert!(matches!(
        factor_univariate_polynomial_with_limits(
            &input,
            FactorizationLimits {
                max_factorization_nodes: 1,
                ..limits
            }
        )
        .unwrap(),
        FactorizationOutcome::ResourceExhausted(FactorizationResourceLimit {
            resource: FactorizationResource::FactorizationNodes,
            limit: 1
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
        primes.fields(),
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

#[test]
fn factors_degree_above_64_irreducible_and_reducible_polynomials() {
    // Degree-65 polynomial z^65 + 2*z + 3 = (z + 1) * (degree-64 irreducible).
    let mut deg65_reducible = vec![0; 66];
    deg65_reducible[0] = 3;
    deg65_reducible[1] = 2;
    deg65_reducible[65] = 1;
    let poly65 = integer_polynomial(&deg65_reducible);
    let factored65 = complete(&poly65);
    assert_eq!(factored65.unit(), &BigRational::one());
    let degrees65: Vec<_> = factored65
        .factors()
        .iter()
        .map(|factor| (factor_coefficients(factor).len() - 1, factor.multiplicity()))
        .collect();
    assert_eq!(degrees65, vec![(1, 1), (64, 1)]);
    let rebuilt65 = factored65
        .factors()
        .iter()
        .fold(Polynomial::one(), |acc, factor| {
            acc.mul(factor.polynomial()).unwrap()
        });
    assert_eq!(rebuilt65, poly65);

    // Eisenstein irreducible degree-65 polynomial: z^65 + 2*z + 2.
    let mut deg65_irred = vec![0; 66];
    deg65_irred[0] = 2;
    deg65_irred[1] = 2;
    deg65_irred[65] = 1;
    let irreducible = integer_polynomial(&deg65_irred);
    let irred_factored = complete(&irreducible);
    assert_eq!(irred_factored.unit(), &BigRational::one());
    assert_eq!(irred_factored.factors().len(), 1);
    assert_eq!(irred_factored.factors()[0].polynomial(), &irreducible);
    assert_eq!(irred_factored.factors()[0].multiplicity(), 1);

    // Reducible degree-70 product: (z^35 + z + 1) * (z^35 + z^2 + 1).
    let mut left_coeffs = vec![0; 36];
    left_coeffs[0] = 1;
    left_coeffs[1] = 1;
    left_coeffs[35] = 1;
    let mut right_coeffs = vec![0; 36];
    right_coeffs[0] = 1;
    right_coeffs[2] = 1;
    right_coeffs[35] = 1;
    let left = integer_polynomial(&left_coeffs);
    let right = integer_polynomial(&right_coeffs);
    let product = left.mul(&right).unwrap();
    let factored = complete(&product);
    assert_eq!(factored.unit(), &BigRational::one());
    assert!(factored.factors().len() >= 2);
    let rebuilt = factored
        .factors()
        .iter()
        .fold(Polynomial::one(), |acc, factor| {
            acc.mul(factor.polynomial()).unwrap()
        });
    assert_eq!(rebuilt, product);
}
