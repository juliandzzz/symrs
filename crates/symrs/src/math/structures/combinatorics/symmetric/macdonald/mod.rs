//! Monic Macdonald and Hall–Littlewood symmetric functions in the monomial basis.
//!
//! Coefficients are reduced elements of `Q(q,t)`, with symbol names `q` and `t`.
//! Generically `P_λ(q,q) = s_λ`, `P_λ(0,t)` is the Hall–Littlewood `P_λ(t)`,
//! `P_λ(q,1) = m_λ`, and `P_λ(1,t) = e_{λ′}` with conjugate partition `λ′`.
//! In particular `m_(1^n) = e_n`; the `t=1` specialization is not elementary
//! for arbitrary `λ`. These identities on parameter lines need not agree at
//! their intersection: `P_(2)` has coefficient `(1+q)(1-t)/(1-qt)` at
//! `m_(1,1)`, which has no joint limit at `(q,t)=(1,1)`.

use std::collections::{BTreeMap, HashMap};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};
use symrs_algebra::{
    Polynomial, PolynomialError, RationalFunction, RationalFunctionError, polynomial::Monomial,
};
use symrs_core::Symbol;
use thiserror::Error;

use super::super::{CombinatoricsError, binomial_row, integer_partitions};
use super::{SymmetricBasis, SymmetricError, SymmetricFunction};

/// Maximum degree for the exact parametric operator calculation.
pub const MAX_MACDONALD_DEGREE: usize = 8;

/// A sparse, homogeneous monomial expansion over `Q(q,t)`.
#[derive(Clone, Debug, Eq, PartialEq)]
#[must_use]
pub struct MacdonaldPolynomial {
    terms: BTreeMap<Vec<usize>, RationalFunction>,
}

/// Input, specialization, or coefficient arithmetic errors.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum MacdonaldError {
    /// The active cancellation scope interrupted the computation.
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    /// A partition must list positive parts in nonincreasing order.
    #[error("partition parts must be positive and nonincreasing")]
    InvalidPartition,
    /// The sum of the partition parts exceeds the supported degree.
    #[error("partition degree exceeds {MAX_MACDONALD_DEGREE}")]
    DegreeLimitExceeded,
    /// A raw parameter had denominator zero.
    #[error("parameter {0} has zero denominator")]
    InvalidParameter(&'static str),
    /// The reduced denominator of the indicated monomial coefficient vanishes.
    #[error("coefficient of m_{0:?} is undefined at the supplied parameters")]
    UndefinedSpecialization(Vec<usize>),
    /// Exact partition enumeration failed.
    #[error(transparent)]
    Partitions(#[from] CombinatoricsError),
    /// Exact rational-function arithmetic failed.
    #[error(transparent)]
    Arithmetic(#[from] RationalFunctionError),
    /// The exact monomial expansion could not enter the classical basis API.
    #[error(transparent)]
    Classical(#[from] SymmetricError),
}

/// Computes the monic Macdonald function `P_λ(x;q,t)`.
///
/// `partition` must list positive parts in nonincreasing order; `[]` represents 1.
///
/// # Errors
/// Returns an error for invalid partitions, degrees above
/// [`MAX_MACDONALD_DEGREE`], or a failure of exact coefficient arithmetic.
pub fn macdonald_p(partition: &[usize]) -> Result<MacdonaldPolynomial, MacdonaldError> {
    crate::check_cancelled()?;
    let degree = partition_degree(partition)?;
    let partitions = integer_partitions(degree)?
        .into_iter()
        .filter(|lower| dominates(partition, lower))
        .collect::<Vec<_>>();
    Ok(MacdonaldPolynomial {
        terms: monic_eigenvector(partitions, degree)?,
    })
}

/// Computes the monic Hall–Littlewood function `P_λ(x;t)`.
///
/// This restricts the reduced Macdonald coefficients to `q=0`, leaving `t`
/// formal. No coefficient retains a denominator on this line.
///
/// # Errors
/// Returns the same input and arithmetic errors as [`macdonald_p`].
pub fn hall_littlewood_p(partition: &[usize]) -> Result<MacdonaldPolynomial, MacdonaldError> {
    let substitutions = HashMap::from([(Symbol::new("q"), RationalFunction::zero())]);
    let mut polynomial = macdonald_p(partition)?;
    for coefficient in polynomial.terms.values_mut() {
        crate::check_cancelled()?;
        *coefficient = coefficient.substitute(&substitutions)?;
    }
    polynomial
        .terms
        .retain(|_, coefficient| !coefficient.is_zero());
    Ok(polynomial)
}

impl MacdonaldPolynomial {
    /// Iterates over nonzero monomial coefficients in lexicographic partition order.
    pub fn terms(&self) -> impl ExactSizeIterator<Item = (&[usize], &RationalFunction)> {
        self.terms
            .iter()
            .map(|(partition, coefficient)| (partition.as_slice(), coefficient))
    }

    /// Returns the coefficient of `m_partition`, or `None` for zero.
    #[must_use]
    pub fn coefficient(&self, partition: &[usize]) -> Option<&RationalFunction> {
        self.terms.get(partition)
    }

    /// Evaluates both parameters exactly, giving the nonzero monomial coefficients.
    ///
    /// # Errors
    /// Rejects invalid rational parameters. If a reduced denominator still
    /// vanishes, returns [`MacdonaldError::UndefinedSpecialization`] rather
    /// than selecting a limiting direction. In particular, simultaneous
    /// evaluation at `q=t=1` is not a diagonal or a `t=1` line limit.
    pub fn evaluate(
        &self,
        q: &BigRational,
        t: &BigRational,
    ) -> Result<SymmetricFunction, MacdonaldError> {
        let mut values = HashMap::new();
        for (name, value) in [("q", q), ("t", t)] {
            if value.denom().is_zero() {
                return Err(MacdonaldError::InvalidParameter(name));
            }
            values.insert(Symbol::new(name), value.clone());
        }
        let terms = self
            .terms()
            .map(
                |(partition, coefficient)| match coefficient.evaluate(&values) {
                    Ok(value) => Ok((partition.to_vec(), value)),
                    Err(RationalFunctionError::UndefinedAtPoint) => {
                        Err(MacdonaldError::UndefinedSpecialization(partition.to_vec()))
                    }
                    Err(other) => Err(other.into()),
                },
            )
            .collect::<Result<Vec<_>, _>>()?;
        Ok(SymmetricFunction::from_terms(
            SymmetricBasis::Monomial,
            terms,
        )?)
    }
}

fn partition_degree(partition: &[usize]) -> Result<usize, MacdonaldError> {
    if partition.last() == Some(&0) || partition.windows(2).any(|pair| pair[0] < pair[1]) {
        return Err(MacdonaldError::InvalidPartition);
    }
    partition.iter().try_fold(0_usize, |degree, &part| {
        degree
            .checked_add(part)
            .filter(|&degree| degree <= MAX_MACDONALD_DEGREE)
            .ok_or(MacdonaldError::DegreeLimitExceeded)
    })
}

fn dominates(upper: &[usize], lower: &[usize]) -> bool {
    let mut upper_sum = 0;
    let mut lower_sum = 0;
    lower.iter().enumerate().all(|(index, &part)| {
        upper_sum += upper.get(index).copied().unwrap_or(0);
        lower_sum += part;
        upper_sum >= lower_sum
    })
}

// In a degree-n component, n variables suffice to distinguish every monomial.
// Descending lexicographic order extends dominance and gives forward substitution
// in the eigenvalue equation D P_λ = E_λ P_λ.
fn monic_eigenvector(
    partitions: Vec<Vec<usize>>,
    degree: usize,
) -> Result<BTreeMap<Vec<usize>, RationalFunction>, MacdonaldError> {
    let compositions = partitions
        .iter()
        .map(|partition| {
            let mut padded = partition.clone();
            padded.resize(degree, 0);
            padded
        })
        .collect::<Vec<_>>();
    let binomials = (0..degree)
        .map(|power| {
            binomial_row(power)
                .enumerate()
                .map(|(k, choose)| {
                    let choose = choose.to_i64().expect("bounded operator degree");
                    if (power - k).is_multiple_of(2) {
                        choose
                    } else {
                        -choose
                    }
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    // The integral form J_λ = c_λ P_λ has polynomial coefficients. Work in
    // that normalization to keep the triangular updates in Q[q,t].
    let normalization =
        integral_form_factor(&compositions[0]).map_err(RationalFunctionError::from)?;
    let top_eigenvalue = eigenvalue(&compositions[0]);
    let mut rhs = vec![Polynomial::zero(); partitions.len()];
    let mut terms = BTreeMap::new();
    for (index, partition) in partitions.into_iter().enumerate() {
        crate::check_cancelled()?;
        let source = &compositions[index];
        let coefficient = if index == 0 {
            normalization.clone()
        } else if rhs[index].is_zero() {
            continue;
        } else {
            let difference = &top_eigenvalue - eigenvalue(source);
            RationalFunction::new(rhs[index].clone(), difference)?.to_polynomial()?
        };
        let mut lower = compositions[index + 1..]
            .iter()
            .zip(&mut rhs[index + 1..])
            .filter(|(target, _)| dominates(source, target));
        if let Some(first) = lower.next() {
            let orbit = distinct_permutations(source);
            for (target, sum) in std::iter::once(first).chain(lower) {
                crate::check_cancelled()?;
                let entry = operator_entry(&orbit, target, &binomials);
                if !entry.is_zero() {
                    *sum += coefficient
                        .mul(&entry)
                        .map_err(RationalFunctionError::from)?;
                }
            }
        }
        let reduced = if index == 0 {
            RationalFunction::one()
        } else {
            RationalFunction::new(coefficient, normalization.clone())?
        };
        terms.insert(partition, reduced);
    }
    Ok(terms)
}

// c_λ = ∏_{s∈λ} (1 − q^arm(s) t^(leg(s)+1)).
fn integral_form_factor(partition: &[usize]) -> Result<Polynomial, PolynomialError> {
    let mut product = Polynomial::one();
    for (row, &width) in partition.iter().enumerate() {
        for column in 0..width {
            let arm = width - 1 - column;
            let leg = partition[row + 1..]
                .iter()
                .take_while(|&&width| width > column)
                .count();
            let factor = parameter_polynomial([(0, 0, 1), (arm, leg + 1, -1)].into_iter());
            product = product.mul(&factor)?;
        }
    }
    Ok(product)
}

fn eigenvalue(partition: &[usize]) -> Polynomial {
    parameter_polynomial(partition.iter().rev().enumerate().map(|(t, &q)| (q, t, 1)))
}

fn distinct_permutations(descending: &[usize]) -> Vec<Vec<usize>> {
    let mut composition: Vec<_> = descending.iter().rev().copied().collect();
    let mut orbit = vec![composition.clone()];
    while let Some(pivot) = composition.windows(2).rposition(|pair| pair[0] < pair[1]) {
        let successor = composition
            .iter()
            .rposition(|part| *part > composition[pivot])
            .expect("an ascent has a larger element to its right");
        composition.swap(pivot, successor);
        composition[pivot + 1..].reverse();
        orbit.push(composition.clone());
    }
    orbit
}

// Extract [x^target] from the sum of ∏_{j≠i}(t x_i-x_j)/(x_i-x_j) T_{q,i}
// on the source orbit. Expand each factor in the ratio x_later/x_earlier.
// The target fixes a unique shift for every j≠i; the equal total degrees then
// force the shift at i. The common Vandermonde denominator leaves an
// alternating polynomial numerator divisible by the Vandermonde.
fn operator_entry(orbit: &[Vec<usize>], target: &[usize], binomials: &[Vec<i64>]) -> Polynomial {
    // Each entry sums at most n! n 2^(n−1) in absolute value (n ≤ 8).
    let mut coefficients = [[0_i64; MAX_MACDONALD_DEGREE]; MAX_MACDONALD_DEGREE + 1];
    for source in orbit {
        for (pivot, &q_power) in source.iter().enumerate() {
            if let Some((t_power, shifts, sign)) = transfer_weight(source, target, pivot) {
                for (offset, &coefficient) in binomials[shifts].iter().enumerate() {
                    coefficients[q_power][t_power + offset] += sign * coefficient;
                }
            }
        }
    }
    parameter_polynomial(coefficients.into_iter().enumerate().flat_map(|(q, row)| {
        row.into_iter()
            .enumerate()
            .map(move |(t, coefficient)| (q, t, coefficient))
    }))
}

// For j < i the expansion has constant 1 and positive-power coefficient 1−t;
// for j > i these are t and t−1. Return the factor sign · t^power (t−1)^shifts.
fn transfer_weight(
    source: &[usize],
    target: &[usize],
    pivot: usize,
) -> Option<(usize, usize, i64)> {
    let mut t_power = 0;
    let mut shifts = 0;
    let mut sign = 1;
    for (j, (&a, &b)) in source.iter().zip(target).enumerate() {
        if j < pivot {
            if a < b {
                return None;
            }
            if a > b {
                shifts += 1;
                sign = -sign;
            }
        } else if j > pivot {
            if a > b {
                return None;
            }
            if a < b {
                shifts += 1;
            } else {
                t_power += 1;
            }
        }
    }
    Some((t_power, shifts, sign))
}

fn parameter_polynomial(terms: impl Iterator<Item = (usize, usize, i64)>) -> Polynomial {
    let terms = terms
        .filter(|&(_, _, value)| value != 0)
        .map(|(q, t, value)| {
            let exponents =
                [q, t].map(|power| u32::try_from(power).expect("bounded operator degree"));
            (
                Monomial(Box::new(exponents)),
                BigRational::from_integer(BigInt::from(value)),
            )
        })
        .collect();
    Polynomial {
        variables: vec![Symbol::new("q"), Symbol::new("t")],
        terms,
    }
}

#[cfg(test)]
mod tests;
