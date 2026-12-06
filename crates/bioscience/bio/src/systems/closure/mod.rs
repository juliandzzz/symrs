//! Symbolic cumulants and zero-high-cumulant moment closures.
//!
//! A multi-index `α` stores the powers of each coordinate in state order; its
//! raw moment is `E[∏ Xᵢ^αᵢ]`, not divided by factorials. Cumulants use the
//! same indexing, with one argument per occurrence of a coordinate.
//! Formulae use exact arithmetic and may be returned in factored form.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use symrs_core::Expr;
use thiserror::Error;

pub mod cme;

const MAX_SUBINDICES: u64 = 256;

/// Failure to convert an index or evaluate a moment formula.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum ClosureError {
    #[error("coordinate {coordinate} is outside dimension {dimension}")]
    InvalidCoordinate { coordinate: usize, dimension: usize },
    #[error("multiplicity of coordinate {coordinate} exceeds u32::MAX")]
    MultiplicityOverflow { coordinate: usize },
    #[error("missing raw moment for powers {powers:?}")]
    MissingMoment { powers: Vec<u32> },
    #[error("multi-index exceeds the {limit}-subindex computation limit")]
    SubindexLimit { limit: u64 },
}

/// Raw moment estimated under an ansatz, not certified for the original law.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MomentClosure {
    retained_order: u32,
    estimate: Expr,
}

impl MomentClosure {
    /// Highest cumulant order retained by the ansatz.
    #[must_use]
    pub fn retained_order(&self) -> u32 {
        self.retained_order
    }

    /// Raw moment expression under the stated ansatz.
    #[must_use]
    pub fn estimate(&self) -> &Expr {
        &self.estimate
    }
}

/// Counts occurrences of each zero-based coordinate, in state order.
/// For example, `[1, 0, 1]` in dimension two gives powers `[1, 2]`.
///
/// # Errors
/// An index is outside the dimension, or its multiplicity cannot fit in `u32`.
pub fn powers_from_indices(dimension: usize, indices: &[usize]) -> Result<Vec<u32>, ClosureError> {
    let mut powers = vec![0_u32; dimension];
    for &coordinate in indices {
        let power = powers
            .get_mut(coordinate)
            .ok_or(ClosureError::InvalidCoordinate {
                coordinate,
                dimension,
            })?;
        *power = power
            .checked_add(1)
            .ok_or(ClosureError::MultiplicityOverflow { coordinate })?;
    }
    Ok(powers)
}

/// Computes the exact joint cumulant for `powers` from normalized raw moments.
///
/// `raw_moment` supplies every nonzero componentwise subindex of `powers`,
/// including `powers` itself. For the zero index the result is zero and the
/// lookup is not called, since the constant term of `log E[exp(t·X)]` is zero.
/// This is a formal coefficient identity and requires no convergence of the
/// generating series.
///
/// # Errors
/// A required raw moment is missing or the index has more than 256
/// subindices (including zero).
pub fn moment_to_cumulant(
    powers: &[u32],
    mut raw_moment: impl FnMut(&[u32]) -> Option<Expr>,
) -> Result<Expr, ClosureError> {
    let order = bounded_order(powers)?;
    if order == 0 {
        return Ok(Expr::integer(0));
    }
    let table = moment_table(powers, order, order, &mut raw_moment)?;
    Ok(table.cumulants[powers].clone())
}

/// Estimates a raw moment by setting all cumulants above `retained_order` to zero.
///
/// Order two is the Gaussian closure; order zero sets every positive-degree
/// moment to zero. The normalized zero-index moment is always one, and other
/// moments at or below `retained_order` are returned directly from `raw_moment`.
/// The lookup never needs to provide moments of higher order than retained.
/// This is a formal ansatz and does not check whether the resulting moments
/// admit a probability law.
///
/// # Errors
/// A required raw moment is missing or a reconstruction would require visiting
/// more than 256 subindices (including zero).
pub fn zero_high_cumulant(
    powers: &[u32],
    retained_order: u32,
    mut raw_moment: impl FnMut(&[u32]) -> Option<Expr>,
) -> Result<MomentClosure, ClosureError> {
    let estimate = if powers.iter().all(|&power| power == 0) {
        Expr::integer(1)
    } else if retained_order == 0 {
        Expr::integer(0)
    } else if powers
        .iter()
        .try_fold(retained_order, |remaining, &power| {
            remaining.checked_sub(power)
        })
        .is_some()
    {
        require_moment(powers, &mut raw_moment)?
    } else {
        let order = bounded_order(powers)?;
        let table = moment_table(powers, order, retained_order, &mut raw_moment)?;
        table.moments[powers].clone()
    };
    Ok(MomentClosure {
        retained_order,
        estimate,
    })
}

struct MomentTable {
    moments: BTreeMap<Vec<u32>, Expr>,
    cumulants: BTreeMap<Vec<u32>, Expr>,
}

fn moment_table(
    powers: &[u32],
    order: u32,
    retained_order: u32,
    raw_moment: &mut impl FnMut(&[u32]) -> Option<Expr>,
) -> Result<MomentTable, ClosureError> {
    let mut table = MomentTable {
        moments: BTreeMap::from([(vec![0; powers.len()], Expr::integer(1))]),
        cumulants: BTreeMap::new(),
    };
    for index in subindices(powers, order).skip(1) {
        let degree = index.iter().sum::<u32>();
        let moment = if degree <= retained_order {
            let moment = require_moment(&index, raw_moment)?;
            let tail = table.partition_tail(&index, degree - 1);
            let cumulant = Expr::add([moment.clone(), Expr::mul([Expr::integer(-1), tail])]);
            table.cumulants.insert(index.clone(), cumulant);
            moment
        } else {
            table.partition_tail(&index, retained_order)
        };
        table.moments.insert(index, moment);
    }
    Ok(table)
}

impl MomentTable {
    // Choose the block containing one distinguished occurrence. The other
    // occurrences in that block are selected with per-coordinate binomials;
    // all partitions of the complement are already summed in its raw moment.
    fn partition_tail(&self, index: &[u32], block_order: u32) -> Expr {
        if block_order == 0 {
            return Expr::integer(0);
        }
        let anchor = index
            .iter()
            .position(|&power| power > 0)
            .expect("nonzero recurrence index");
        let mut available = index.to_vec();
        available[anchor] -= 1;
        Expr::add(subindices(&available, block_order - 1).map(|mut block| {
            let multiplicity = available
                .iter()
                .zip(&block)
                .map(|(&n, &k)| binomial(n, k))
                .product::<BigInt>();
            block[anchor] += 1;
            let complement = index
                .iter()
                .zip(&block)
                .map(|(power, chosen)| power - chosen)
                .collect::<Vec<_>>();
            Expr::mul([
                Expr::integer(multiplicity),
                self.cumulants[&block].clone(),
                self.moments[&complement].clone(),
            ])
        }))
    }
}

fn require_moment(
    powers: &[u32],
    raw_moment: &mut impl FnMut(&[u32]) -> Option<Expr>,
) -> Result<Expr, ClosureError> {
    raw_moment(powers).ok_or_else(|| ClosureError::MissingMoment {
        powers: powers.to_vec(),
    })
}

fn bounded_order(powers: &[u32]) -> Result<u32, ClosureError> {
    let mut subindices = 1;
    for &power in powers {
        subindices *= u64::from(power) + 1;
        if subindices > MAX_SUBINDICES {
            return Err(ClosureError::SubindexLimit {
                limit: MAX_SUBINDICES,
            });
        }
    }
    // The total degree is at most the size of its subindex box minus one.
    Ok(powers.iter().sum())
}

// Lexicographic enumeration visits each proper subindex before its parent.
fn subindices(bounds: &[u32], max_degree: u32) -> impl Iterator<Item = Vec<u32>> + '_ {
    let mut next = Some(vec![0; bounds.len()]);
    let mut degree = 0;
    std::iter::from_fn(move || {
        let powers = next.as_mut()?;
        let current = powers.clone();
        for (power, &bound) in powers.iter_mut().zip(bounds).rev() {
            if *power < bound && degree < max_degree {
                *power += 1;
                degree += 1;
                return Some(current);
            }
            degree -= *power;
            *power = 0;
        }
        next = None;
        Some(current)
    })
}

fn binomial(n: u32, k: u32) -> BigInt {
    let k = k.min(n - k);
    (1..=k).fold(BigInt::from(1), |value, i| value * (n - k + i) / i)
}

#[cfg(test)]
mod tests {
    use symrs_core::{DomainCondition, expand};

    use super::*;

    #[test]
    fn fourth_cumulant_matches_univariate_partition_polynomial() {
        let actual = moment_to_cumulant(&[4], |powers| Some(raw(powers))).unwrap();
        let (a, b, c, d) = (raw(&[1]), raw(&[2]), raw(&[3]), raw(&[4]));
        let expected = Expr::add([
            d,
            term(-4, [a.clone(), c]),
            term(-3, [pow(&b, 2)]),
            term(12, [pow(&a, 2), b]),
            term(-6, [pow(&a, 4)]),
        ]);
        assert_polynomial(&actual, &expected);
    }

    #[test]
    fn fourth_cumulant_counts_repeated_mixed_indices_by_occurrence() {
        let powers = powers_from_indices(2, &[1, 0, 0, 1]).unwrap();
        assert_eq!(powers, [2, 2]);
        let actual = moment_to_cumulant(&powers, |powers| Some(raw(powers))).unwrap();
        let (a, b) = (raw(&[1, 0]), raw(&[0, 1]));
        let (xx, xy, yy) = (raw(&[2, 0]), raw(&[1, 1]), raw(&[0, 2]));
        let expected = Expr::add([
            raw(&[2, 2]),
            term(-2, [a.clone(), raw(&[1, 2])]),
            term(-2, [b.clone(), raw(&[2, 1])]),
            term(-1, [xx.clone(), yy.clone()]),
            term(-2, [pow(&xy, 2)]),
            term(2, [xx, pow(&b, 2)]),
            term(2, [yy, pow(&a, 2)]),
            term(8, [a.clone(), b.clone(), xy]),
            term(-6, [pow(&a, 2), pow(&b, 2)]),
        ]);
        assert_polynomial(&actual, &expected);
    }

    #[test]
    fn third_order_closure_reconstructs_through_multiple_omitted_orders() {
        let mut requested = Vec::new();
        let closure = zero_high_cumulant(&[5], 3, |powers| {
            requested.push(powers[0]);
            (1..=3).contains(&powers[0]).then(|| raw(powers))
        })
        .unwrap();
        let (a, b, c) = (raw(&[1]), raw(&[2]), raw(&[3]));
        let expected = Expr::add([
            term(10, [b.clone(), c]),
            term(-15, [a.clone(), pow(&b, 2)]),
            term(6, [pow(&a, 5)]),
        ]);
        assert_eq!(requested, [1, 2, 3]);
        assert_eq!(closure.retained_order(), 3);
        assert_polynomial(closure.estimate(), &expected);
    }

    #[test]
    fn gaussian_mixed_fourth_moment_matches_noncentered_wick_formula() {
        let closure = zero_high_cumulant(&[2, 2], 2, |powers| {
            (powers.iter().sum::<u32>() <= 2).then(|| raw(powers))
        })
        .unwrap();
        let (a, b) = (raw(&[1, 0]), raw(&[0, 1]));
        let (v, w, c) = (
            Expr::add([raw(&[2, 0]), term(-1, [pow(&a, 2)])]),
            Expr::add([raw(&[0, 2]), term(-1, [pow(&b, 2)])]),
            Expr::add([raw(&[1, 1]), term(-1, [a.clone(), b.clone()])]),
        );
        let expected = Expr::add([
            term(1, [pow(&a, 2), pow(&b, 2)]),
            term(1, [v.clone(), pow(&b, 2)]),
            term(1, [w.clone(), pow(&a, 2)]),
            term(4, [a, b, c.clone()]),
            term(1, [v, w]),
            term(2, [pow(&c, 2)]),
        ]);
        assert_eq!(closure.retained_order(), 2);
        assert_polynomial(closure.estimate(), &expected);
    }

    #[test]
    fn gaussian_mixed_sixth_moment_counts_both_pairing_types() {
        let closure = zero_high_cumulant(&[4, 2], 2, |powers| match powers {
            [1, 0] | [0, 1] => Some(Expr::integer(0)),
            [2, 0] | [1, 1] | [0, 2] => Some(raw(powers)),
            _ => None,
        })
        .unwrap();
        let (v, w, c) = (raw(&[2, 0]), raw(&[0, 2]), raw(&[1, 1]));
        // The Y occurrences are paired with each other (3 pairings) or with
        // two distinct X occurrences (4×3 pairings).
        let expected = Expr::add([term(3, [pow(&v, 2), w]), term(12, [v, pow(&c, 2)])]);
        assert_polynomial(closure.estimate(), &expected);
    }

    #[test]
    fn gaussian_moment_uses_integer_coefficients_beyond_machine_word() {
        let closure = zero_high_cumulant(&[36], 2, |powers| match powers {
            [1] => Some(Expr::integer(0)),
            [2] => Some(Expr::integer(1)),
            _ => None,
        })
        .unwrap();
        assert_eq!(
            closure.estimate(),
            &Expr::integer(221_643_095_476_699_771_875_u128), // 35!!
        );
    }

    #[test]
    fn cancellation_preserves_the_domain_of_supplied_moments() {
        let condition = DomainCondition::NonZero(Expr::symbol("closure_domain"));
        let guarded_zero = Expr::integer(0).with_domain_condition(condition);
        let lookup = |powers: &[u32]| {
            Some(if powers == [1] {
                guarded_zero.clone()
            } else {
                Expr::integer(0)
            })
        };
        assert_eq!(moment_to_cumulant(&[3], lookup).unwrap(), guarded_zero);
        assert_eq!(
            zero_high_cumulant(&[4], 2, lookup).unwrap().estimate(),
            &guarded_zero,
        );
    }

    #[test]
    fn order_zero_and_retained_moments_do_not_reconstruct() {
        assert_eq!(
            moment_to_cumulant(&[], |_| unreachable!()).unwrap(),
            Expr::integer(0),
        );
        assert_eq!(
            zero_high_cumulant(&[0, 0], 0, |_| unreachable!())
                .unwrap()
                .estimate(),
            &Expr::integer(1),
        );
        assert_eq!(
            zero_high_cumulant(&[300, 0], 0, |_| unreachable!())
                .unwrap()
                .estimate(),
            &Expr::integer(0),
        );
        let closure = zero_high_cumulant(&[300, 0], 300, |powers| {
            assert_eq!(powers, [300, 0]);
            Some(raw(powers))
        })
        .unwrap();
        assert_eq!(closure.estimate(), &raw(&[300, 0]));
    }

    #[test]
    fn rejects_missing_input_and_out_of_bound_indices() {
        assert_eq!(
            powers_from_indices(2, &[0, 2]),
            Err(ClosureError::InvalidCoordinate {
                coordinate: 2,
                dimension: 2,
            }),
        );
        let missing = ClosureError::MissingMoment { powers: vec![1] };
        assert_eq!(moment_to_cumulant(&[2], |_| None), Err(missing.clone()));
        assert_eq!(zero_high_cumulant(&[4], 2, |_| None), Err(missing));
        let oversized = ClosureError::SubindexLimit { limit: 256 };
        assert_eq!(
            moment_to_cumulant(&[16, 16], |_| unreachable!()),
            Err(oversized.clone()),
        );
        assert_eq!(
            zero_high_cumulant(&[u32::MAX, u32::MAX], 2, |_| unreachable!()),
            Err(oversized),
        );
    }

    fn raw(powers: &[u32]) -> Expr {
        Expr::apply(
            "closure_test_moment",
            powers.iter().copied().map(Expr::integer),
        )
    }

    fn pow(base: &Expr, degree: u32) -> Expr {
        Expr::pow(base.clone(), degree).unwrap()
    }

    fn term<const N: usize>(coefficient: i32, factors: [Expr; N]) -> Expr {
        Expr::mul(std::iter::once(Expr::integer(coefficient)).chain(factors))
    }

    fn assert_polynomial(actual: &Expr, expected: &Expr) {
        assert_eq!(expand(actual).unwrap(), expand(expected).unwrap());
    }
}
