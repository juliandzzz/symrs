//! Exact Routh arrays, Hurwitz inequalities, and parametric stability regions.

use std::collections::BTreeSet;

use num_rational::BigRational;
use num_traits::Signed;
use symrs::real_geometry::{
    CadLimits,
    formula::{RealFormula, RelationOp},
    qe::eliminate_quantifiers,
};
use symrs::{DomainCondition, Expr, RationalFunction, RealAlgebraic, Symbol};

use super::ControlError;
use super::exact::{
    bounded_field, check_order, conjunction, covers_nonempty_domain, determinant, domain_formula,
    field, field_relation, fresh_symbol,
};

/// Routh array and equivalent strict Hurwitz tests for an exact real polynomial.
#[derive(Clone, Debug)]
pub struct RouthTable {
    rows: Vec<Vec<Expr>>,
    pivot_variables: Vec<Symbol>,
    positive: Vec<Expr>,
    domain: Vec<DomainCondition>,
}

impl RouthTable {
    /// Builds the array from descending coefficients, dividing by the
    /// leading coefficient. A zero row is replaced by the derivative of
    /// the auxiliary polynomial in the preceding row.
    pub fn new(coefficients: &[Expr]) -> Result<Self, ControlError> {
        let (monic, domain) = normalize(coefficients)?;
        let mut occupied = coefficients
            .iter()
            .flat_map(Expr::free_symbols_iter)
            .cloned()
            .collect();
        let mut pivot_variables = Vec::new();
        let mut rows = routh_rows(&monic, &mut occupied, &mut pivot_variables)?;
        for entry in rows.iter_mut().flatten() {
            *entry = entry.with_conditions(domain.iter().cloned());
        }
        let positive = hurwitz_conditions(&monic)?
            .iter()
            .map(RationalFunction::to_expr)
            .collect::<Result<_, _>>()?;
        Ok(Self {
            rows,
            pivot_variables,
            positive,
            domain,
        })
    }

    /// The rows for powers `sⁿ, …, 1`, including the auxiliary-row and
    /// infinitesimal-pivot replacements. Use [`Self::rhp_root_count`] for the
    /// open right-half-plane count of a specialized table and [`Self::is_hurwitz`]
    /// for strict stability. Rebuild the table after
    /// specialization if the rows degenerate differently.
    pub fn rows(&self) -> impl ExactSizeIterator<Item = &[Expr]> {
        self.rows.iter().map(Vec::as_slice)
    }

    /// Formal positive infinitesimals used at identically zero first entries
    /// of nonzero rows, in the order they were introduced. The perturbation
    /// retains any factor common to that row and its predecessor. A later
    /// infinitesimal tends to zero before earlier ones; none is a system parameter.
    pub fn infinitesimal_pivots(&self) -> &[Symbol] {
        &self.pivot_variables
    }

    /// Expressions that must all be strictly positive. These are the first
    /// `n − 1` principal Hurwitz determinants and the constant coefficient;
    /// their joint positivity is equivalent to all roots having negative real part.
    /// Use [`Self::stability_region`] to include the coefficient domains.
    pub fn stability_inequalities(&self) -> impl ExactSizeIterator<Item = &Expr> {
        self.positive.iter()
    }

    /// Exact polynomial inequalities over the reals, including denominator
    /// nonvanishing and degree-preserving specialization of the leading term.
    pub fn stability_region(&self) -> Result<RealFormula, ControlError> {
        let mut tests = vec![domain_formula(&self.domain)?];
        for value in &self.positive {
            tests.push(field_relation(&field(value)?, RelationOp::Gt)?);
        }
        Ok(conjunction(tests))
    }

    /// Checks strict Hurwitz stability with the default CAD limits. A table
    /// with free parameters is tested uniformly over its stored coefficient
    /// domain, including declared symbol assumptions; use [`Self::is_stable_at`]
    /// to test one exact parameter specialization.
    pub fn is_hurwitz(&self) -> Result<bool, ControlError> {
        let limits = CadLimits::default();
        let mut tests = Vec::with_capacity(self.positive.len());
        for value in &self.positive {
            tests.push(field_relation(&field(value)?, RelationOp::Gt)?);
        }
        let domain = domain_formula(&self.domain)?;
        let stability = conjunction(tests);
        covers_nonempty_domain(&domain, &stability, limits)
    }

    /// Counts roots strictly in the right half-plane, with multiplicity.
    /// Rebuild the table from specialized coefficients if it has parameters.
    pub fn rhp_root_count(&self) -> Result<usize, ControlError> {
        if !domain_formula(&self.domain)?.evaluate(&[], CadLimits::default())? {
            return Err(ControlError::OutsideRouthDomain);
        }
        let mut negative = false;
        let mut changes = 0;
        for row in &self.rows {
            let pivot = field(&row[0])?;
            let next = self.leading_is_negative(pivot.numerator())?
                != self.leading_is_negative(pivot.denominator())?;
            changes += usize::from(next != negative);
            negative = next;
        }
        Ok(changes)
    }

    /// Checks the strict Hurwitz conditions after exact rational numerical
    /// specialization. A lost degree, zero denominator, or marginal pole is
    /// not strictly Hurwitz. Missing parameter values are typed errors.
    pub fn is_stable_at(
        &self,
        assignments: &[(Symbol, BigRational)],
        limits: CadLimits,
    ) -> Result<bool, ControlError> {
        let sample = assignments
            .iter()
            .map(|(name, value)| Ok((name.clone(), RealAlgebraic::from_rational(value.clone())?)))
            .collect::<Result<Vec<_>, ControlError>>()?;
        Ok(self.stability_region()?.evaluate(&sample, limits)?)
    }

    /// Existentially eliminates selected tuning parameters from the exact
    /// stability region, i.e. finds where *some* real tuning is Hurwitz.
    pub fn project_stability(
        &self,
        tuning_parameters: &[Symbol],
        limits: CadLimits,
    ) -> Result<RealFormula, ControlError> {
        let formula = tuning_parameters
            .iter()
            .rev()
            .fold(self.stability_region()?, |body, name| {
                RealFormula::Exists(name.clone(), Box::new(body))
            });
        Ok(eliminate_quantifiers(&formula, limits)?)
    }

    fn leading_is_negative(&self, polynomial: &symrs::Polynomial) -> Result<bool, ControlError> {
        let mut powers_by_priority = Vec::with_capacity(polynomial.variables().len());
        for (axis, variable) in polynomial.variables().iter().enumerate() {
            let introduced = self
                .pivot_variables
                .iter()
                .position(|pivot| pivot == variable)
                .ok_or(ControlError::ParameterizedRouthCount)?;
            powers_by_priority.push((introduced, axis));
        }
        powers_by_priority.sort_unstable_by_key(|&(priority, _)| std::cmp::Reverse(priority));
        let (_, coefficient) = polynomial
            .terms()
            .min_by(|(left, _), (right, _)| {
                powers_by_priority
                    .iter()
                    .map(|&(_, axis)| left[axis])
                    .cmp(powers_by_priority.iter().map(|&(_, axis)| right[axis]))
            })
            .expect("Routh column pivots are nonzero");
        Ok(coefficient.is_negative())
    }
}

pub(super) fn hurwitz_conditions(
    monic: &[RationalFunction],
) -> Result<Vec<RationalFunction>, ControlError> {
    let degree = monic.len() - 1;
    if degree == 0 {
        return Ok(Vec::new());
    }
    let minors = (1..degree).map(|size| {
        determinant(size, |row, column| {
            Ok((2 * column + 1)
                .checked_sub(row)
                .and_then(|index| monic.get(index))
                .cloned()
                .unwrap_or_else(RationalFunction::zero))
        })
    });
    minors.chain([Ok(monic[degree].clone())]).collect()
}

fn normalize(
    coefficients: &[Expr],
) -> Result<(Vec<RationalFunction>, Vec<DomainCondition>), ControlError> {
    let degree = coefficients
        .len()
        .checked_sub(1)
        .ok_or(ControlError::InvalidPolynomial("Routh input"))?;
    check_order(degree)?;
    let mut domain: Vec<_> = coefficients
        .iter()
        .flat_map(Expr::domain_conditions)
        .cloned()
        .collect();
    let mut values = coefficients
        .iter()
        .map(field)
        .collect::<Result<Vec<_>, _>>()?;
    let leading = std::mem::replace(&mut values[0], RationalFunction::one());
    if leading.is_zero() {
        return Err(ControlError::InvalidPolynomial("Routh input"));
    }
    if leading.as_rational().is_none() {
        domain.push(DomainCondition::NonZero(leading.to_expr()?));
    }
    for value in &mut values[1..] {
        *value = bounded_field(value.div(&leading)?)?;
    }
    domain.sort_unstable();
    domain.dedup();
    Ok((values, domain))
}

fn routh_rows(
    monic: &[RationalFunction],
    occupied: &mut BTreeSet<Symbol>,
    pivots: &mut Vec<Symbol>,
) -> Result<Vec<Vec<Expr>>, ControlError> {
    let degree = monic.len() - 1;
    let width = degree / 2 + 1;
    let first = |parity| {
        (0..width)
            .map(|i| {
                monic
                    .get(2 * i + parity)
                    .cloned()
                    .unwrap_or_else(RationalFunction::zero)
            })
            .collect::<Vec<_>>()
    };
    let mut rows = vec![first(0)];
    for row_index in 1..=degree {
        let previous = &rows[row_index - 1];
        let mut row = if row_index == 1 {
            first(1)
        } else {
            next_row(&rows[row_index - 2], previous)?
        };
        if row.iter().all(RationalFunction::is_zero) {
            row = auxiliary_derivative(previous, degree + 1 - row_index)?;
        } else if row[0].is_zero() {
            let pivot = fresh_symbol("__routh_epsilon_", occupied);
            regularize_pivot(previous, &mut row, degree - row_index, &pivot)?;
            occupied.insert(pivot.clone());
            pivots.push(pivot);
        }
        rows.push(row);
    }
    rows.iter()
        .map(|row| row.iter().map(|value| Ok(value.to_expr()?)).collect())
        .collect()
}

fn next_row(
    older: &[RationalFunction],
    previous: &[RationalFunction],
) -> Result<Vec<RationalFunction>, ControlError> {
    let ratio = bounded_field(older[0].div(&previous[0])?)?;
    let mut row = older[1..]
        .iter()
        .zip(&previous[1..])
        .map(|(upper, lower)| bounded_field(upper.sub(&bounded_field(ratio.mul(lower)?)?)?))
        .collect::<Result<Vec<_>, _>>()?;
    row.push(RationalFunction::zero());
    Ok(row)
}

fn regularize_pivot(
    previous: &[RationalFunction],
    row: &mut [RationalFunction],
    order: usize,
    pivot: &Symbol,
) -> Result<(), ControlError> {
    let common = row_gcd(previous, row, order)?;
    let leading = common.last().expect("the previous row is nonzero");
    let scale = bounded_field(RationalFunction::variable(pivot.clone()).div(leading)?)?;
    // A perturbation of just the first entry can move common imaginary-axis
    // roots into the RHP. Add ε times the monic GCD, shifted to the row order.
    // The GCD is even or odd because the two rows have opposite parity.
    for (entry, coefficient) in row.iter_mut().zip(common.iter().rev().step_by(2)) {
        let perturbation = bounded_field(scale.mul(coefficient)?)?;
        *entry = bounded_field(entry.add(&perturbation)?)?;
    }
    Ok(())
}

fn row_gcd(
    previous: &[RationalFunction],
    row: &[RationalFunction],
    order: usize,
) -> Result<Vec<RationalFunction>, ControlError> {
    let polynomial = |row: &[RationalFunction], order| {
        (0..=order)
            .rev()
            .map(|offset| {
                if offset % 2 == 0 {
                    row[offset / 2].clone()
                } else {
                    RationalFunction::zero()
                }
            })
            .collect::<Vec<_>>()
    };
    let mut upper = polynomial(previous, order + 1);
    let mut lower = polynomial(row, order);
    trim_polynomial(&mut lower);
    while let Some(leading) = lower.last() {
        if lower.len() == 1 {
            return Ok(vec![RationalFunction::one()]);
        }
        while upper.len() >= lower.len() {
            let offset = upper.len() - lower.len();
            let ratio = bounded_field(upper.last().expect("nonempty dividend").div(leading)?)?;
            upper.pop();
            for (entry, term) in upper[offset..].iter_mut().zip(&lower) {
                *entry = bounded_field(entry.sub(&bounded_field(ratio.mul(term)?)?)?)?;
            }
            trim_polynomial(&mut upper);
        }
        std::mem::swap(&mut upper, &mut lower);
    }
    Ok(upper)
}

fn trim_polynomial(polynomial: &mut Vec<RationalFunction>) {
    while polynomial.last().is_some_and(RationalFunction::is_zero) {
        polynomial.pop();
    }
}

fn auxiliary_derivative(
    previous: &[RationalFunction],
    order: usize,
) -> Result<Vec<RationalFunction>, ControlError> {
    previous
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let power = order.saturating_sub(2 * index);
            let power = RationalFunction::from_rational(BigRational::from_integer(power.into()));
            bounded_field(value.mul(&power)?)
        })
        .collect()
}
