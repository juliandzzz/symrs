use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

/// An exact rational function of the group dimension, in lowest terms with monic denominator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DimensionRational {
    numerator: Vec<BigRational>,
    denominator: Vec<BigRational>,
}

impl DimensionRational {
    /// Numerator coefficients in ascending degree. Zero is represented by `[0]`.
    pub fn numerator(&self) -> &[BigRational] {
        &self.numerator
    }

    /// Monic denominator coefficients in ascending degree.
    pub fn denominator(&self) -> &[BigRational] {
        &self.denominator
    }

    /// Evaluate away from genuine poles. This does not perform rank-deficient Haar continuation;
    /// use the group-specific `_at` or numeric Haar API at small dimensions.
    pub fn evaluate(&self, dimension: impl Into<BigInt>) -> Option<BigRational> {
        let dimension = BigRational::from_integer(dimension.into());
        let denominator = evaluate(&self.denominator, &dimension);
        (!denominator.is_zero()).then(|| evaluate(&self.numerator, &dimension) / denominator)
    }
}

pub(super) fn sum_linear_fractions(terms: Vec<(BigRational, Vec<i32>)>) -> DimensionRational {
    let terms = terms
        .into_iter()
        .filter(|(weight, _)| !weight.is_zero())
        .map(|(weight, factors)| (weight, multiplicities(&factors)))
        .collect::<Vec<_>>();
    let mut common = BTreeMap::<i32, usize>::new();
    for (_, factors) in &terms {
        for (&shift, &count) in factors {
            let multiplicity = common.entry(shift).or_default();
            *multiplicity = (*multiplicity).max(count);
        }
    }
    let mut numerator = vec![BigRational::zero()];
    for (weight, factors) in terms {
        let mut contribution = vec![weight];
        for (&shift, &count) in &common {
            for _ in factors.get(&shift).copied().unwrap_or_default()..count {
                times_linear(&mut contribution, shift);
            }
        }
        numerator.resize(numerator.len().max(contribution.len()), BigRational::zero());
        for (sum, coeff) in numerator.iter_mut().zip(contribution) {
            *sum += coeff;
        }
    }
    while numerator.len() > 1 && numerator.last().is_some_and(Zero::is_zero) {
        numerator.pop();
    }
    let mut denominator = vec![BigRational::one()];
    if !numerator[0].is_zero() || numerator.len() > 1 {
        for (shift, count) in common {
            for _ in 0..count {
                if let Some(quotient) = divide_linear(&numerator, shift) {
                    numerator = quotient;
                } else {
                    times_linear(&mut denominator, shift);
                }
            }
        }
    }
    DimensionRational {
        numerator,
        denominator,
    }
}

pub(super) fn evaluate_linear_fractions(
    terms: Vec<(BigRational, Vec<i32>)>,
    dimension: usize,
) -> BigRational {
    let dimension = BigInt::from(dimension);
    terms
        .into_iter()
        .map(|(weight, shifts)| {
            let denominator = shifts
                .into_iter()
                .map(|s| &dimension + s)
                .product::<BigInt>();
            weight / denominator
        })
        .sum()
}

fn multiplicities(shifts: &[i32]) -> BTreeMap<i32, usize> {
    let mut counts = BTreeMap::new();
    for &shift in shifts {
        *counts.entry(shift).or_default() += 1;
    }
    counts
}

fn times_linear(poly: &mut Vec<BigRational>, shift: i32) {
    let shift = BigInt::from(shift);
    poly.push(BigRational::zero());
    for i in (1..poly.len()).rev() {
        poly[i] = &poly[i] * &shift + &poly[i - 1];
    }
    poly[0] *= shift;
}

fn divide_linear(poly: &[BigRational], shift: i32) -> Option<Vec<BigRational>> {
    if poly.len() == 1 {
        return None;
    }
    let shift = BigInt::from(shift);
    let mut carry = BigRational::zero();
    let mut quotient = Vec::with_capacity(poly.len() - 1);
    for coeff in poly[1..].iter().rev() {
        carry = coeff - &carry * &shift;
        quotient.push(carry.clone());
    }
    if poly[0] != carry * shift {
        return None;
    }
    quotient.reverse();
    Some(quotient)
}

fn evaluate(poly: &[BigRational], x: &BigRational) -> BigRational {
    poly.iter()
        .rev()
        .fold(BigRational::zero(), |sum, coeff| sum * x + coeff)
}
