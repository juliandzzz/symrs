//! Exact row-wise verification of the FlashAttention online softmax recurrence.
//!
//! For visible rational logits `s_i`, choose the largest rational step `h > 0`
//! dividing their pairwise differences (use `h = 1` if all logits tie). A state
//! with maximum `m` stores the denominator `Z` and each weighted numerator `N`
//! as polynomials in `t`, where `t^((m - s_i)/h)` means `exp(s_i - m)` at
//! `t = exp(-h)`. Rebasing from `m` to `M >= m` multiplies both accumulators
//! by `t^((M - m)/h)`. The exponents add, so every processed key keeps its
//! correct weight; ties have weight one. Thus `Z > 0` whenever a visible row
//! exists, and a common rational logit shift changes only the maximum.
//!
//! The checker compares expanded coefficients against a dense sum indexed by
//! the final gaps, not by replaying the online update. Equality as polynomials
//! implies equality at the positive real interpretation of `t`. This relies
//! on exact rational arithmetic, the SymRS `Expr`/`Polynomial` kernel, and the
//! real exponential addition law. The lattice is selected from the whole query
//! for this verifier; this does not verify a floating-point kernel, score
//! generation, or resource/I/O complexity.

use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use symrs::math::{integer_gcd, integer_lcm};
use symrs::{Expr, Polynomial, PolynomialError};
use thiserror::Error;

const WEIGHT_VARIABLE: &str = "flash_attention_t";

/// The exact, verified attention state for a query with at least one visible key.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VerifiedAttention {
    maximum: BigRational,
    step: BigRational,
    denominator: Expr,
    numerator: Vec<Expr>,
}

impl VerifiedAttention {
    /// The largest visible logit.
    pub fn maximum(&self) -> &BigRational {
        &self.maximum
    }

    /// The positive `h` in the interpretation `flash_attention_t = exp(-h)`.
    pub fn exponential_step(&self) -> &BigRational {
        &self.step
    }

    /// One numerator per value coordinate, and the common positive denominator
    /// (at `flash_attention_t = exp(-h)`). The attention output is their quotient.
    pub fn polynomial_ratio(&self) -> (&[Expr], &Expr) {
        (&self.numerator, &self.denominator)
    }
}

/// Invalid input, a polynomial representation limit, or a failed verification.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum FlashAttentionError {
    #[error("expected {expected} value rows, got {actual}")]
    ValueCount { expected: usize, actual: usize },
    #[error("value row {index} has width {actual}; expected {expected}")]
    ValueWidth {
        index: usize,
        expected: usize,
        actual: usize,
    },
    #[error("logit {index} has a zero rational denominator")]
    InvalidLogit { index: usize },
    #[error("value at row {index}, coordinate {coordinate} has a zero rational denominator")]
    InvalidValue { index: usize, coordinate: usize },
    #[error("tile index {index} is outside the row of length {len}")]
    IndexOutOfBounds { index: usize, len: usize },
    #[error("row index {index} occurs more than once in the tiles")]
    RepeatedIndex { index: usize },
    #[error("row index {index} is missing from the tiles")]
    MissingIndex { index: usize },
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    #[error("the online and dense maxima differ")]
    MaximumMismatch,
    #[error("the online and dense denominators differ")]
    DenominatorMismatch,
    #[error("the online and dense numerator widths differ")]
    NumeratorWidthMismatch,
    #[error("the online and dense numerators differ at coordinate {coordinate}")]
    NumeratorMismatch { coordinate: usize },
}

/// Verifies a tiled online softmax for one query against dense masked attention.
///
/// `None` logits are masked. Value rows must be rectangular, but the numeric
/// contents of masked rows are ignored. Tiles are disjoint lists of row indices
/// that together cover every index (including masked indices) exactly once.
/// Tile order, order within each tile, and noncontiguous membership are arbitrary;
/// empty tiles are allowed. An empty or entirely masked query returns `Ok(None)`:
/// there is no maximum and no normalized value, and no division is performed.
///
/// # Errors
/// Returns an error for an invalid shape, rational, or partition, for a reduced
/// gap degree above `u32::MAX`, or if the exact coefficient check fails.
pub fn verify_tiled_attention(
    logits: &[Option<BigRational>],
    values: &[Vec<BigRational>],
    tiles: &[&[usize]],
) -> Result<Option<VerifiedAttention>, FlashAttentionError> {
    validate_partition(logits.len(), tiles)?;
    let row = normalize_row(logits, values)?;
    let step = exponential_step(&row);
    let mut online: Option<OnlineState> = None;
    for tile in tiles {
        if let Some(local) = OnlineState::for_tile(&row, tile, &step)? {
            online = Some(match online {
                Some(previous) => previous.merge(local, &step)?,
                None => local,
            });
        }
    }
    verify_dense(&row, online, step)
}

fn validate_partition(len: usize, tiles: &[&[usize]]) -> Result<(), FlashAttentionError> {
    let mut seen = vec![false; len];
    for &index in tiles.iter().flat_map(|tile| tile.iter()) {
        let visited = seen
            .get_mut(index)
            .ok_or(FlashAttentionError::IndexOutOfBounds { index, len })?;
        if std::mem::replace(visited, true) {
            return Err(FlashAttentionError::RepeatedIndex { index });
        }
    }
    if let Some(index) = seen.iter().position(|visited| !visited) {
        return Err(FlashAttentionError::MissingIndex { index });
    }
    Ok(())
}

struct VisibleEntry {
    logit: BigRational,
    value: Vec<BigRational>,
}

fn normalize_row(
    logits: &[Option<BigRational>],
    values: &[Vec<BigRational>],
) -> Result<Vec<Option<VisibleEntry>>, FlashAttentionError> {
    if logits.len() != values.len() {
        return Err(FlashAttentionError::ValueCount {
            expected: logits.len(),
            actual: values.len(),
        });
    }
    let width = values.first().map_or(0, Vec::len);
    logits
        .iter()
        .zip(values)
        .enumerate()
        .map(|(index, (logit, value))| {
            if value.len() != width {
                return Err(FlashAttentionError::ValueWidth {
                    index,
                    expected: width,
                    actual: value.len(),
                });
            }
            let Some(logit) = logit else {
                return Ok(None);
            };
            let logit =
                normalized_ratio(logit).ok_or(FlashAttentionError::InvalidLogit { index })?;
            let value = value
                .iter()
                .enumerate()
                .map(|(coordinate, value)| {
                    normalized_ratio(value)
                        .ok_or(FlashAttentionError::InvalidValue { index, coordinate })
                })
                .collect::<Result<_, _>>()?;
            Ok(Some(VisibleEntry { logit, value }))
        })
        .collect()
}

fn normalized_ratio(ratio: &BigRational) -> Option<BigRational> {
    // BigRational::new_raw allows unreduced fractions and a zero denominator.
    (!ratio.denom().is_zero())
        .then(|| BigRational::new(ratio.numer().clone(), ratio.denom().clone()))
}

fn exponential_step(row: &[Option<VisibleEntry>]) -> BigRational {
    let mut logits = row.iter().flatten().map(|entry| &entry.logit);
    let Some(origin) = logits.next() else {
        return BigRational::one();
    };
    let step = logits
        .map(|logit| logit - origin)
        .fold(BigRational::zero(), |gcd, gap| {
            // Both fractions are reduced, so gcd(a/b, c/d) = gcd(a,c)/lcm(b,d).
            BigRational::new(
                integer_gcd(gcd.numer(), gap.numer()),
                integer_lcm(gcd.denom(), gap.denom()),
            )
        });
    if step.is_zero() {
        BigRational::one()
    } else {
        step
    }
}

fn gap_degree(gap: BigRational, step: &BigRational) -> Result<u32, FlashAttentionError> {
    let degree = gap / step;
    assert!(
        degree.is_integer() && !degree.is_negative(),
        "nonnegative lattice gap"
    );
    degree
        .numer()
        .to_u32()
        .ok_or(PolynomialError::ExponentOverflow.into())
}

struct OnlineState {
    maximum: BigRational,
    denominator: Expr,
    numerator: Vec<Expr>,
}

impl OnlineState {
    fn for_tile(
        row: &[Option<VisibleEntry>],
        tile: &[usize],
        step: &BigRational,
    ) -> Result<Option<Self>, FlashAttentionError> {
        let entries = tile.iter().filter_map(|&index| row[index].as_ref());
        let Some(peak) = entries.clone().max_by(|a, b| a.logit.cmp(&b.logit)) else {
            return Ok(None);
        };
        let mut denominator_terms = Vec::new();
        let mut numerator_terms = vec![Vec::new(); peak.value.len()];
        for entry in entries {
            let weight = weight_monomial(&peak.logit - &entry.logit, step)?;
            for (terms, value) in numerator_terms.iter_mut().zip(&entry.value) {
                terms.push(Expr::mul([
                    weight.clone(),
                    Expr::from_normalized_rational(value.clone()),
                ]));
            }
            denominator_terms.push(weight);
        }
        Ok(Some(Self {
            maximum: peak.logit.clone(),
            denominator: Expr::add(denominator_terms),
            numerator: numerator_terms.into_iter().map(Expr::add).collect(),
        }))
    }

    fn merge(self, tile: Self, step: &BigRational) -> Result<Self, FlashAttentionError> {
        let maximum = std::cmp::max(&self.maximum, &tile.maximum).clone();
        let previous_scale = weight_monomial(&maximum - &self.maximum, step)?;
        let tile_scale = weight_monomial(&maximum - &tile.maximum, step)?;
        let merge_sum = |previous, next| {
            let rebased = Expr::add([
                Expr::mul([previous_scale.clone(), previous]),
                Expr::mul([tile_scale.clone(), next]),
            ]);
            // Keep the state shallow even when each tile raises the maximum.
            Polynomial::from_expr(&rebased).map(|p| p.to_expr())
        };
        Ok(Self {
            maximum,
            denominator: merge_sum(self.denominator, tile.denominator)?,
            numerator: self
                .numerator
                .into_iter()
                .zip(tile.numerator)
                .map(|(previous, next)| merge_sum(previous, next))
                .collect::<Result<_, _>>()?,
        })
    }
}

fn weight_monomial(gap: BigRational, step: &BigRational) -> Result<Expr, FlashAttentionError> {
    let degree = gap_degree(gap, step)?;
    Ok(if degree == 0 {
        Expr::integer(1)
    } else {
        Expr::pow(Expr::symbol(WEIGHT_VARIABLE), degree)
            .expect("positive integer power of a symbol")
    })
}

fn verify_dense(
    row: &[Option<VisibleEntry>],
    online: Option<OnlineState>,
    step: BigRational,
) -> Result<Option<VerifiedAttention>, FlashAttentionError> {
    let entries = row.iter().flatten();
    let peak = entries.clone().max_by(|a, b| a.logit.cmp(&b.logit));
    let (state, peak) = match (online, peak) {
        (None, None) => return Ok(None),
        (Some(state), Some(peak)) if state.maximum == peak.logit => (state, peak),
        _ => return Err(FlashAttentionError::MaximumMismatch),
    };
    if state.numerator.len() != peak.value.len() {
        return Err(FlashAttentionError::NumeratorWidthMismatch);
    }

    let mut bins: BTreeMap<u32, Vec<&VisibleEntry>> = BTreeMap::new();
    for entry in entries {
        let degree = gap_degree(&peak.logit - &entry.logit, &step)?;
        bins.entry(degree).or_default().push(entry);
    }
    let counts = bins
        .iter()
        .map(|(&degree, entries)| (degree, BigRational::from_integer(entries.len().into())));
    let denominator = check_coefficients(
        &state.denominator,
        counts,
        FlashAttentionError::DenominatorMismatch,
    )?;
    let numerator = state
        .numerator
        .iter()
        .enumerate()
        .map(|(coordinate, expression)| {
            let sums = bins.iter().filter_map(|(&degree, entries)| {
                let coefficient = entries
                    .iter()
                    .map(|entry| &entry.value[coordinate])
                    .sum::<BigRational>();
                (!coefficient.is_zero()).then_some((degree, coefficient))
            });
            check_coefficients(
                expression,
                sums,
                FlashAttentionError::NumeratorMismatch { coordinate },
            )
        })
        .collect::<Result<_, _>>()?;
    Ok(Some(VerifiedAttention {
        maximum: state.maximum,
        step,
        denominator,
        numerator,
    }))
}

fn check_coefficients(
    expression: &Expr,
    expected: impl Iterator<Item = (u32, BigRational)>,
    mismatch: FlashAttentionError,
) -> Result<Expr, FlashAttentionError> {
    let expanded = Polynomial::from_expr(expression)?;
    let in_ring = match expanded.variables() {
        [] => true,
        [variable] => variable.name() == WEIGHT_VARIABLE,
        _ => false,
    };
    // A constant has no inferred variables and its exponent vector is empty.
    let actual = expanded
        .terms()
        .map(|(powers, coefficient)| (powers.first().copied().unwrap_or(0), coefficient.clone()));
    if !in_ring || !actual.eq(expected) {
        return Err(mismatch);
    }
    Ok(expanded.to_expr())
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;

    use super::*;

    #[test]
    fn arbitrary_partitions_match_dense_coefficients_with_ties_and_cancellation() {
        let logits = [
            Some(q(1, 3)),
            Some(q(-1, 6)),
            Some(q(5, 6)),
            Some(q(5, 6)),
            None,
            Some(q(1, 3)),
        ];
        let values = [
            vec![q(1, 2), q(0, 1), q(2, 1)],
            vec![q(7, 1), q(-1, 3), q(0, 1)],
            vec![q(3, 1), q(1, 2), q(9, 1)],
            vec![q(-3, 1), q(1, 2), q(-9, 1)],
            vec![q(100, 1), q(200, 1), q(300, 1)],
            vec![q(3, 2), q(-4, 1), q(-2, 1)],
        ];
        let t = Expr::symbol(WEIGHT_VARIABLE);
        let square = Expr::pow(t.clone(), 2).unwrap();
        let expected_denominator = Expr::add([
            Expr::integer(2),
            Expr::mul([Expr::integer(2), t.clone()]),
            square.clone(),
        ]);
        let expected_numerators = [
            Expr::add([
                Expr::mul([Expr::integer(2), t.clone()]),
                Expr::mul([Expr::integer(7), square.clone()]),
            ]),
            Expr::add([
                Expr::integer(1),
                Expr::mul([Expr::integer(-4), t]),
                Expr::mul([Expr::rational(-1, 3).unwrap(), square]),
            ]),
            Expr::integer(0),
        ];
        let partitions: &[&[&[usize]]] = &[
            &[&[1], &[5, 0], &[2, 3], &[4]],
            &[&[4], &[3, 2], &[0, 5], &[1]],
            &[&[], &[0, 3, 4], &[5, 1, 2], &[]],
            &[&[4, 1, 2, 0, 5, 3]],
        ];

        for tiles in partitions {
            let certificate = verify_tiled_attention(&logits, &values, tiles)
                .unwrap()
                .unwrap();
            assert_eq!(certificate.maximum(), &q(5, 6));
            assert_eq!(certificate.exponential_step(), &q(1, 2));
            assert_eq!(
                certificate.polynomial_ratio(),
                (&expected_numerators[..], &expected_denominator)
            );
        }
    }

    #[test]
    fn common_exact_shift_changes_only_the_maximum() {
        let logits = [Some(q(-2, 3)), None, Some(q(1, 5)), Some(q(1, 5))];
        let shift = BigRational::new(BigInt::one() << 200usize, BigInt::from(97));
        let shifted_logits = logits
            .clone()
            .map(|logit| logit.map(|logit| logit + &shift));
        let values = [vec![q(2, 3)], vec![q(0, 1)], vec![q(1, 11)], vec![q(2, 7)]];
        let before = verify_tiled_attention(&logits, &values, &[&[0], &[3, 1], &[2]])
            .unwrap()
            .unwrap();
        let after = verify_tiled_attention(&shifted_logits, &values, &[&[2, 0], &[1, 3]])
            .unwrap()
            .unwrap();

        assert_eq!(after.maximum(), &(before.maximum() + shift));
        assert_eq!(before.exponential_step(), &q(13, 15));
        assert_eq!(after.exponential_step(), before.exponential_step());
        assert_eq!(after.polynomial_ratio(), before.polynomial_ratio());
    }

    #[test]
    fn equal_logits_count_every_visible_row_at_degree_zero() {
        let logits = [Some(q(-3, 2)), Some(q(-3, 2)), Some(q(-3, 2))];
        let values = [vec![q(1, 2)], vec![q(1, 3)], vec![q(-1, 6)]];
        let proof = verify_tiled_attention(&logits, &values, &[&[1, 2], &[0]])
            .unwrap()
            .unwrap();
        let (numerator, denominator) = proof.polynomial_ratio();
        assert_eq!(proof.exponential_step(), &BigRational::one());
        assert_eq!(denominator, &Expr::integer(3));
        assert_eq!(numerator, &[Expr::rational(2, 3).unwrap()]);
    }

    #[test]
    fn empty_and_all_masked_queries_have_no_normalized_value() {
        assert_eq!(verify_tiled_attention(&[], &[], &[]), Ok(None));
        let uninspected = BigRational::new_raw(1.into(), 0.into());
        let values = [vec![uninspected.clone()], vec![uninspected]];
        assert_eq!(
            verify_tiled_attention(&[None, None], &values, &[&[], &[1], &[0], &[]]),
            Ok(None)
        );
        assert_eq!(
            verify_tiled_attention(&[None, None], &values, &[&[1]]),
            Err(FlashAttentionError::MissingIndex { index: 0 })
        );
    }

    #[test]
    fn zero_width_visible_values_still_have_a_positive_denominator() {
        let proof = verify_tiled_attention(&[Some(q(3, 4))], &[vec![]], &[&[0]])
            .unwrap()
            .unwrap();
        let (numerator, denominator) = proof.polynomial_ratio();
        assert!(numerator.is_empty());
        assert_eq!(denominator, &Expr::integer(1));
    }

    #[test]
    fn partition_must_cover_every_index_exactly_once() {
        let logits = [Some(q(1, 1)), None];
        let values = [vec![], vec![]];
        assert_eq!(
            verify_tiled_attention(&logits, &values, &[&[0, 1], &[1]]),
            Err(FlashAttentionError::RepeatedIndex { index: 1 })
        );
        assert_eq!(
            verify_tiled_attention(&logits, &values, &[&[0, 0], &[1]]),
            Err(FlashAttentionError::RepeatedIndex { index: 0 })
        );
        assert_eq!(
            verify_tiled_attention(&logits, &values, &[&[0, 2]]),
            Err(FlashAttentionError::IndexOutOfBounds { index: 2, len: 2 })
        );
        assert_eq!(
            verify_tiled_attention(&logits, &values, &[&[0]]),
            Err(FlashAttentionError::MissingIndex { index: 1 })
        );
    }

    #[test]
    fn row_shape_and_visible_rational_payloads_are_checked() {
        let logits = [Some(q(1, 1)), None];
        assert_eq!(
            verify_tiled_attention(&logits, &[vec![]], &[&[0, 1]]),
            Err(FlashAttentionError::ValueCount {
                expected: 2,
                actual: 1
            })
        );
        assert_eq!(
            verify_tiled_attention(&logits, &[vec![q(1, 1)], vec![]], &[&[0, 1]]),
            Err(FlashAttentionError::ValueWidth {
                index: 1,
                expected: 1,
                actual: 0
            })
        );
        let invalid = BigRational::new_raw(1.into(), 0.into());
        assert_eq!(
            verify_tiled_attention(&[Some(invalid.clone())], &[vec![]], &[&[0]]),
            Err(FlashAttentionError::InvalidLogit { index: 0 })
        );
        assert_eq!(
            verify_tiled_attention(&[Some(q(1, 1))], &[vec![invalid]], &[&[0]]),
            Err(FlashAttentionError::InvalidValue {
                index: 0,
                coordinate: 0
            })
        );
        let proof = verify_tiled_attention(
            &[Some(BigRational::new_raw((-6).into(), (-4).into()))],
            &[vec![BigRational::new_raw(6.into(), (-4).into())]],
            &[&[0]],
        )
        .unwrap()
        .unwrap();
        assert_eq!(proof.maximum(), &q(3, 2));
        assert_eq!(
            proof.polynomial_ratio().0,
            &[Expr::rational(-3, 2).unwrap()]
        );
    }

    #[test]
    fn sparse_degree_boundary_is_supported_and_overflow_is_reported() {
        let largest = BigRational::from_integer(u32::MAX.into());
        let logits = [Some(q(0, 1)), Some(q(1, 1)), Some(largest.clone())];
        let values = [vec![], vec![], vec![]];
        let proof = verify_tiled_attention(&logits, &values, &[&[0, 1], &[2]])
            .unwrap()
            .unwrap();
        let denominator = Polynomial::from_expr(proof.polynomial_ratio().1).unwrap();
        let terms = denominator
            .terms()
            .map(|(degrees, coefficient)| (degrees[0], coefficient.clone()));
        assert!(terms.eq([0, u32::MAX - 1, u32::MAX].map(|degree| (degree, q(1, 1)))));

        let logits = [Some(q(0, 1)), Some(q(1, 1)), Some(largest + q(1, 1))];
        let partitions: &[&[&[usize]]] = &[&[&[0, 1], &[2]], &[&[0, 2], &[1]]];
        for tiles in partitions {
            assert_eq!(
                verify_tiled_attention(&logits, &values, tiles),
                Err(FlashAttentionError::Polynomial(
                    PolynomialError::ExponentOverflow
                ))
            );
        }
    }

    #[test]
    fn dense_checker_rejects_wrong_weights_missing_support_and_unrelated_symbols() {
        let row = normalize_row(
            &[Some(q(0, 1)), Some(q(1, 1))],
            &[vec![q(2, 1)], vec![q(3, 1)]],
        )
        .unwrap();
        let t = Expr::symbol(WEIGHT_VARIABLE);
        let correct_denominator = Expr::add([Expr::integer(1), t.clone()]);
        let correct_numerator = Expr::add([Expr::integer(3), Expr::mul([Expr::integer(2), t])]);
        let check = |denominator, numerator| {
            verify_dense(
                &row,
                Some(OnlineState {
                    maximum: q(1, 1),
                    denominator,
                    numerator: vec![numerator],
                }),
                q(1, 1),
            )
        };
        assert_eq!(
            check(Expr::integer(2), correct_numerator),
            Err(FlashAttentionError::DenominatorMismatch)
        );
        assert_eq!(
            check(correct_denominator.clone(), Expr::integer(3)),
            Err(FlashAttentionError::NumeratorMismatch { coordinate: 0 })
        );
        assert_eq!(
            check(
                correct_denominator,
                Expr::add([
                    Expr::integer(3),
                    Expr::mul([Expr::integer(2), Expr::symbol("not_the_exponential")]),
                ]),
            ),
            Err(FlashAttentionError::NumeratorMismatch { coordinate: 0 })
        );
    }

    fn q(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(numerator.into(), denominator.into())
    }
}
