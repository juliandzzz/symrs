//! Resolve first-match predicates on open cells and differentiate their jumps.

use std::{cmp::Ordering, collections::BTreeSet};

use num_rational::BigRational;
use num_traits::{Signed, Zero};

use crate::math::analysis::calculus::differentiate;
use crate::{Expr, ExprView, MAX_PIECEWISE_BRANCHES, Piecewise, PiecewiseError, Predicate, Symbol};

use super::{
    DistributionError, Region, check_order, check_work, delta, evaluate_trace,
    rational_coefficients, shift, validate_domain, validate_smooth_value,
};

/// The regular and point-supported parts of an ordered piecewise derivative.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PiecewiseDerivative {
    regular: Piecewise,
    singular: Expr,
}

impl PiecewiseDerivative {
    /// The ordinary derivative on each open cell, assigned the right branch at cuts.
    #[must_use]
    pub fn regular(&self) -> &Piecewise {
        &self.regular
    }

    /// The sum of delta derivatives with coefficients given by the jumps.
    #[must_use]
    pub fn singular(&self) -> &Expr {
        &self.singular
    }
}

/// Differentiates an ordered [`Piecewise`] on the real line. Comparisons use
/// products of unrestricted rational affine factors. The first true predicate
/// wins on each open cell; values at isolated points are immaterial. The singular
/// part of the order-`n` derivative is `Σₐ Σⱼ₌₀ⁿ⁻¹ [f⁽ʲ⁾]ₐ δₐ⁽ⁿ⁻¹⁻ʲ⁾`,
/// where the jump is the right trace minus the left trace.
///
/// # Errors
/// Rejects unsupported predicates, uncovered open intervals, or active branches
/// not certified smooth up to their finite endpoints. The regular grammar uses
/// arithmetic, globally smooth elementary heads, and certified nonzero divisors;
/// free parameters are real. Orders above the module bound are rejected.
pub fn piecewise_distributional_derivative(
    piecewise: &Piecewise,
    variable: &Symbol,
    order: usize,
) -> Result<PiecewiseDerivative, DistributionError> {
    check_order(order)?;
    let (cuts, active) = active_cells(piecewise, variable)?;
    let mut regular = active.into_iter().cloned().collect::<Vec<_>>();
    for (index, value) in regular.iter().enumerate() {
        check_work(value)?;
        validate_smooth_value(value)?;
        validate_domain(
            value,
            variable,
            Region::ClosedCell {
                lower: index.checked_sub(1).map(|previous| &cuts[previous]),
                upper: cuts.get(index),
            },
        )?;
    }

    let mut singular = Vec::new();
    for delta_order in (0..order).rev() {
        for (pair, cut) in regular.windows(2).zip(&cuts) {
            if pair[0] != pair[1] {
                let left = evaluate_trace(&pair[0], variable, cut)?;
                let right = evaluate_trace(&pair[1], variable, cut)?;
                let jump = right - left;
                if !jump.is_zero() {
                    singular.push(jump * delta(shift(variable, cut), delta_order));
                }
            }
        }
        for value in &mut regular {
            *value = differentiate(value, variable)?;
            check_work(value)?;
        }
    }

    let default = regular.pop().expect("there is at least one open cell");
    let branches = regular
        .into_iter()
        .zip(&cuts)
        .map(|(value, cut)| (value, Predicate::negative(shift(variable, cut))));
    let regular = Piecewise::new(branches, Some(default))?;
    Ok(PiecewiseDerivative {
        regular,
        singular: Expr::add(singular),
    })
}

fn active_cells<'a>(
    piecewise: &'a Piecewise,
    variable: &Symbol,
) -> Result<(Vec<BigRational>, Vec<&'a Expr>), DistributionError> {
    let mut cuts = BTreeSet::new();
    let mut branches = Vec::new();
    let mut default = piecewise.default();
    for (branch, entry) in piecewise.branches().iter().enumerate() {
        let (form, accepts) = comparison(&entry.condition);
        check_work(&form)?;
        let condition = CellCondition::parse(&form, variable)
            .ok_or(DistributionError::UnsupportedPiecewiseCondition { branch })?;
        let accepts_left = accepts.contains(&condition.left_sign);
        if condition.switches.is_empty()
            || accepts_left == accepts.contains(&condition.left_sign.reverse())
        {
            if accepts_left {
                default = Some(&entry.value);
                break;
            }
            continue;
        }
        cuts.extend(condition.switches.iter().cloned());
        if cuts.len() > MAX_PIECEWISE_BRANCHES {
            return Err(PiecewiseError::ResourceLimit {
                limit: MAX_PIECEWISE_BRANCHES,
            }
            .into());
        }
        branches.push((condition, accepts, &entry.value));
    }

    let mut active = Vec::new();
    let mut effective_cuts = Vec::new();
    for lower in std::iter::once(None).chain(cuts.iter().map(Some)) {
        let value = branches
            .iter()
            .find_map(|(condition, accepts, value)| {
                accepts.contains(&condition.sign(lower)).then_some(*value)
            })
            .or(default)
            .ok_or(DistributionError::UncoveredPiecewiseInterval)?;

        if active.last() != Some(&value) {
            effective_cuts.extend(lower.cloned());
            active.push(value);
        }
    }
    Ok((effective_cuts, active))
}

struct CellCondition {
    left_sign: Ordering,
    switches: Vec<BigRational>,
}

impl CellCondition {
    fn parse(expression: &Expr, variable: &Symbol) -> Option<Self> {
        if !expression.domain_conditions().is_empty() {
            return None;
        }
        let factors = match expression.view() {
            ExprView::Mul(factors) => factors,
            _ => std::slice::from_ref(expression),
        };
        let mut left_sign = Ordering::Greater;
        let mut switches = BTreeSet::new();
        for factor in factors {
            let (base, odd) = match factor.view() {
                ExprView::Pow { base, exponent } if exponent.is_positive() => {
                    (base, exponent.bit(0))
                }
                _ => (factor, true),
            };
            let [intercept, slope] = rational_coefficients(base, variable)?;
            if slope.is_zero() && intercept.is_zero() {
                return Some(Self {
                    left_sign: Ordering::Equal,
                    switches: Vec::new(),
                });
            }
            if !odd {
                continue;
            }
            if slope.is_zero() {
                if intercept.is_negative() {
                    left_sign = left_sign.reverse();
                }
            } else {
                if slope.is_positive() {
                    left_sign = left_sign.reverse();
                }
                let cut = -intercept / slope;
                if !switches.remove(&cut) {
                    switches.insert(cut);
                }
            }
        }
        Some(Self {
            left_sign,
            switches: switches.into_iter().collect(),
        })
    }

    fn sign(&self, lower: Option<&BigRational>) -> Ordering {
        let flips = lower.map_or(0, |lower| self.switches.partition_point(|cut| cut <= lower));
        if flips.is_multiple_of(2) {
            self.left_sign
        } else {
            self.left_sign.reverse()
        }
    }
}

fn comparison(predicate: &Predicate) -> (Expr, &'static [Ordering]) {
    use Ordering::{Equal, Greater, Less};
    match predicate {
        Predicate::Equal { left, right } => (left - right, &[Equal]),
        Predicate::NotEqual { left, right } => (left - right, &[Less, Greater]),
        Predicate::Positive(expr) => (expr.clone(), &[Greater]),
        Predicate::NonNegative(expr) => (expr.clone(), &[Greater, Equal]),
        Predicate::Negative(expr) => (expr.clone(), &[Less]),
        Predicate::NonPositive(expr) => (expr.clone(), &[Less, Equal]),
    }
}
