//! Exact rational polynomial identity tests and probability bounds.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::Polynomial;

use super::InteractiveError;

/// A counterexample if the test found one; a passing seeded test is not a proof.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PitResult {
    NoCounterexample,
    Counterexample(Vec<u64>),
}

/// Exact Schwartz–Zippel bound for a single independent uniform draw per variable.
/// The zero polynomial does not have a false-acceptance probability.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SchwartzZippelBound {
    pub total_degree: u64,
    pub error_bound: BigRational,
}

pub fn schwartz_zippel_bound(
    polynomial: &Polynomial,
    sample_size: u64,
) -> Result<SchwartzZippelBound, InteractiveError> {
    if sample_size == 0 {
        return Err(InteractiveError::EmptySample);
    }
    let total_degree = polynomial
        .terms()
        .map(|(powers, _)| powers.iter().map(|&power| u64::from(power)).sum())
        .max()
        .unwrap_or(0);
    Ok(SchwartzZippelBound {
        total_degree,
        error_bound: BigRational::new(total_degree.min(sample_size).into(), sample_size.into()),
    })
}

/// Tests the exact tensor product hitting set with `degree_i + 1` points in coordinate i.
/// A passing result proves the polynomial is zero, unlike a passing seeded test.
pub fn deterministic_pit(
    polynomial: &Polynomial,
    max_evaluations: usize,
) -> Result<PitResult, InteractiveError> {
    let mut widths = vec![1; polynomial.variables().len()];
    for (powers, _) in polynomial.terms() {
        for (width, &power) in widths.iter_mut().zip(powers) {
            *width = (*width).max(u64::from(power) + 1);
        }
    }
    let size = widths.iter().try_fold(1_usize, |n, &width| {
        n.checked_mul(usize::try_from(width).ok()?)
    });
    let Some(size) = size.filter(|&n| n <= max_evaluations) else {
        return Err(InteractiveError::EvaluationBudget);
    };
    for index in 0..size {
        let mut index = index as u64;
        let point: Vec<_> = widths
            .iter()
            .map(|&width| {
                let coordinate = index % width;
                index /= width;
                coordinate
            })
            .collect();
        if evaluate(polynomial, &point) {
            return Ok(PitResult::Counterexample(point));
        }
    }
    Ok(PitResult::NoCounterexample)
}

/// Reproducible randomized PIT over the rational integers `0..sample_size`.
pub fn randomized_pit(
    polynomial: &Polynomial,
    sample_size: u64,
    trials: usize,
    seed: u64,
) -> Result<PitResult, InteractiveError> {
    randomized_circuit_pit(
        polynomial.variables().len(),
        sample_size,
        trials,
        seed,
        |point| evaluate(polynomial, point),
    )
}

/// Tests an arithmetic circuit without expanding it, using a predicate that is true for
/// nonzero circuit output. The seed is for reproducible experiments, not security.
pub fn randomized_circuit_pit(
    variables: usize,
    sample_size: u64,
    trials: usize,
    mut seed: u64,
    mut is_nonzero: impl FnMut(&[u64]) -> bool,
) -> Result<PitResult, InteractiveError> {
    if sample_size == 0 {
        return Err(InteractiveError::EmptySample);
    }
    let threshold = sample_size.wrapping_neg() % sample_size;
    let mut point = vec![0; variables];
    for _ in 0..trials {
        for coordinate in &mut point {
            *coordinate = loop {
                let sample = splitmix(&mut seed);
                if sample >= threshold {
                    break sample % sample_size;
                }
            };
        }
        if is_nonzero(&point) {
            return Ok(PitResult::Counterexample(point));
        }
    }
    Ok(PitResult::NoCounterexample)
}

fn evaluate(polynomial: &Polynomial, point: &[u64]) -> bool {
    let point: Vec<_> = point.iter().copied().map(BigInt::from).collect();
    let value: BigRational = polynomial
        .terms()
        .map(|(powers, coefficient)| {
            let monomial = point
                .iter()
                .zip(powers)
                .fold(BigInt::one(), |value, (x, &power)| value * x.pow(power));
            coefficient * monomial
        })
        .sum();
    !value.is_zero()
}

fn splitmix(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_add(0x9e3779b97f4a7c15);
    let mut word = *seed;
    word = (word ^ (word >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    word = (word ^ (word >> 27)).wrapping_mul(0x94d049bb133111eb);
    word ^ (word >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs_core::Expr;

    #[test]
    fn grid_and_seeded_trials_distinguish_polynomials_from_identities() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let xy = Polynomial::from_expr(&(x.clone() * y.clone())).unwrap();
        let zero = Polynomial::from_expr(
            &(x.clone() * (x.clone() + y.clone()) - x.clone() * x - y * Expr::symbol("x")),
        )
        .unwrap();
        assert_eq!(
            deterministic_pit(&zero, 16),
            Ok(PitResult::NoCounterexample)
        );
        assert_eq!(
            deterministic_pit(&xy, 4),
            Ok(PitResult::Counterexample(vec![1, 1]))
        );
        assert_eq!(
            deterministic_pit(&xy, 3),
            Err(InteractiveError::EvaluationBudget)
        );
        let bound = schwartz_zippel_bound(&xy, 7).unwrap();
        assert_eq!(bound.total_degree, 2);
        assert_eq!(bound.error_bound, BigRational::new(2.into(), 7.into()));
        let sampled = randomized_pit(&xy, 7, 4, 17).unwrap();
        assert!(matches!(sampled, PitResult::Counterexample(_)));
        assert_eq!(Ok(sampled), randomized_pit(&xy, 7, 4, 17));
    }
}
