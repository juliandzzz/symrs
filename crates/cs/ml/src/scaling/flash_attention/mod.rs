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
use symrs::{Expr, Polynomial, PolynomialError, integer_gcd, integer_lcm};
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
mod tests;
