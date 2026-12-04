use std::f64::consts::PI;

use num_traits::ToPrimitive;

use super::*;

fn rational(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

#[test]
fn catalan_transfer_includes_two_exact_power_corrections() {
    let transfer = singularity_transfer(2, 0).unwrap();
    let alpha = rational(-1, 2);
    let beta = BigRational::zero();
    let weights: Vec<_> = (0..=2)
        .map(|k| transfer.coefficient_weights(k, 0, &alpha, &beta).unwrap())
        .collect();
    assert_eq!(
        weights,
        [
            vec![rational(1, 1)],
            vec![rational(3, 8)],
            vec![rational(25, 128)]
        ]
    );

    // Cat_n = -[z^(n+1)] (1-4z)^(1/2) / 2. Compare in units of 4^n.
    let n = 1_000;
    let m = f64::from(n + 1);
    let correction = weights
        .iter()
        .rev()
        .fold(0.0, |sum, weight| sum / m + weight[0].to_f64().unwrap());
    // The shift supplies a factor -2; Gamma(-1/2) = -2 sqrt(pi).
    let approximation = m.powf(-1.5) * correction / PI.sqrt();
    let exact_scaled = (1..=n).map(|k| 1.0 - 0.5 / f64::from(k)).product::<f64>() / m;
    assert!((approximation / exact_scaled - 1.0).abs() < 2e-10);
}

#[test]
fn transfer_polynomials_match_exact_integer_gamma_ratio() {
    let transfer = singularity_transfer(8, 0).unwrap();
    for alpha in 1..=8 {
        // Gamma(n+a)/(Gamma(n+1) n^(a-1)) = product(1 + j/n, j=1..a-1).
        let product: UniPolynomial = (1..alpha)
            .map(|j| UniPolynomial::from_coefficients([BigRational::one(), rational(j, 1)]))
            .product();
        for (k, polynomial) in transfer.power_polynomials().iter().enumerate() {
            assert_eq!(
                polynomial.evaluate(&rational(alpha, 1)),
                product.coefficient(k)
            );
        }
    }
}

#[test]
fn derangement_egf_transfers_its_pole_but_not_its_factorial_scale() {
    let transfer = singularity_transfer(3, 0).unwrap();
    // exp(-z)/(1-z) has the germ exp(-1)/(1-z) plus an entire function.
    for (k, polynomial) in transfer.power_polynomials().iter().enumerate() {
        assert_eq!(
            polynomial.evaluate(&BigRational::one()),
            rational(i64::from(k == 0), 1)
        );
    }

    // Exact raw counts: D_n = n D_(n-1) + (-1)^n, D_0 = 1.
    let n = 10;
    let raw = (1..=n).fold(1, |count, k| k * count + if k % 2 == 0 { 1 } else { -1 });
    assert_eq!(raw, 1_334_961);
    let factorial = f64::from((1..=n).product::<i32>());
    let amplitude = (-1.0_f64).exp();
    let alternation_bound = 1.0 / f64::from(n + 1);
    assert!((f64::from(raw) / factorial - amplitude).abs() < alternation_bound / factorial);
    assert!((f64::from(raw) - factorial * amplitude).abs() < alternation_bound);
}

#[test]
fn integral_logarithm_recovers_the_harmonic_number_corrections() {
    let transfer = singularity_transfer(2, 2).unwrap();
    let one = BigRational::one();
    // [z^n] log(1/(1-z))/(1-z) = H_n. At alpha=1, reciprocal gamma is 1
    // and its first derivative is Euler's constant.
    for (k, expected) in [[(0, 1), (1, 1)], [(1, 2), (0, 1)], [(-1, 12), (0, 1)]]
        .into_iter()
        .enumerate()
    {
        let weights = transfer.coefficient_weights(k, 1, &one, &one).unwrap();
        assert_eq!(weights, expected.map(|(n, d)| rational(n, d)));
        assert_eq!(
            transfer.coefficient_weights(k, 2, &one, &one).unwrap(),
            [rational(0, 1), rational(0, 1), rational(0, 1)]
        );
    }
}

#[test]
fn fractional_and_negative_logarithms_have_exact_nonterminating_sectors() {
    let transfer = singularity_transfer(1, 2).unwrap();
    let zero = BigRational::zero();
    let half = rational(1, 2);
    let two = rational(2, 1);
    // At alpha=0, 1/Gamma(0) = 0 and its first derivative is 1.
    assert_eq!(
        transfer.coefficient_weights(0, 1, &zero, &half).unwrap(),
        [zero.clone(), half.clone()]
    );
    assert_eq!(
        transfer.coefficient_weights(1, 2, &two, &half).unwrap(),
        [rational(-1, 8), rational(-3, 8), rational(-1, 8)]
    );
    assert_eq!(
        transfer.coefficient_weights(0, 2, &two, &-half).unwrap(),
        [zero.clone(), zero, rational(3, 8)]
    );
}

#[test]
fn order_and_specialization_bounds_are_checked() {
    assert!(matches!(
        singularity_transfer(usize::MAX, 0),
        Err(TransferError::PowerOrder { .. })
    ));
    assert!(matches!(
        singularity_transfer(0, usize::MAX),
        Err(TransferError::LogarithmicOrder { .. })
    ));
    let transfer = singularity_transfer(0, 0).unwrap();
    let one = BigRational::one();
    let oversize = BigRational::from_integer(BigInt::one() << MAX_EXPONENT_BITS);
    assert_eq!(
        transfer.coefficient_weights(1, 0, &one, &one),
        Err(TransferError::CoefficientOutOfRange {
            power: 1,
            logarithm: 0
        })
    );
    assert_eq!(
        transfer.coefficient_weights(0, 0, &one, &oversize),
        Err(TransferError::ExponentSize {
            parameter: "beta",
            maximum: MAX_EXPONENT_BITS
        })
    );
    let invalid = BigRational::new_raw(BigInt::one(), BigInt::zero());
    assert_eq!(
        transfer.coefficient_weights(0, 0, &invalid, &one),
        Err(TransferError::ZeroDenominator { parameter: "alpha" })
    );
}
