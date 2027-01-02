//! From exact primitive curve parametrizations to all local Puiseux sheets.

use std::collections::HashMap;

use num_bigint::BigInt;
use num_rational::BigRational as Q;
use num_traits::{One, Zero};
use symrs_algebra::curves::CurveError;
use symrs_algebra::curves::puiseux::{PuiseuxLimits, puiseux_branches_with_limits};
use symrs_algebra::parametric::symbolic::{ExpansionError, SymbolicExpansion};
use symrs_algebra::{Polynomial, PolynomialError};
use thiserror::Error;

use super::symbolic::{SymbolicSeries, SymbolicSeriesError, puiseux_series_at, trig_value};
use crate::traversal::substitute_symbols;
use crate::{ExactConstant, Expr, ExprError, Symbol};

/// Failure to express all branches at the specified point as local graphs.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum AlgebraicSeriesError {
    #[error(transparent)]
    Cancelled(#[from] crate::Cancelled),
    #[error(transparent)]
    Expression(#[from] ExprError),
    #[error(transparent)]
    Curve(#[from] CurveError),
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    #[error(transparent)]
    Expansion(#[from] ExpansionError),
    #[error(transparent)]
    Series(#[from] SymbolicSeriesError),
    #[error("expected distinct axes and a center independent of both axes")]
    InvalidCenter,
    #[error("a vertical component cannot be expanded as y(x)")]
    VerticalComponent,
    #[error("expected rational local coefficients or a binomial in the dependent variable")]
    ParameterField,
    #[error("the local curve equation must be unguarded")]
    RestrictedEquation,
}

/// All sheets `y(x)` of `equation = 0` through the point `[a, b]`, including
/// the constant `b`. Precision is in powers of `x - a`, not the uniformizer.
/// Distinct sheets are returned separately even when their truncations agree.
///
/// The translated polynomial may have rational coefficients, or be of the
/// form `c (y-b)^n = f(x-a)` with a symbolic unit `c`. In the latter case
/// the seed is the real root on the positive side, subject to its guards.
pub fn algebraic_puiseux_branches(
    equation: &Expr,
    x: &Symbol,
    y: &Symbol,
    point: [&Expr; 2],
    order: usize,
) -> Result<Vec<SymbolicSeries>, AlgebraicSeriesError> {
    crate::check_cancelled()?;
    if x == y
        || point
            .iter()
            .any(|a| a.contains_symbol(x) || a.contains_symbol(y))
    {
        return Err(AlgebraicSeriesError::InvalidCenter);
    }
    if !equation.domain_conditions().is_empty() {
        return Err(AlgebraicSeriesError::RestrictedEquation);
    }
    let [a, b] = point;
    let axes = HashMap::from([
        (x.clone(), Expr::from(x) + a.without_conditions()),
        (y.clone(), Expr::from(y) + b.without_conditions()),
    ]);
    let local = substitute_symbols(equation, &axes, |name, args| Ok(Expr::apply(name, args)))?;
    match Polynomial::from_expr(&local) {
        Ok(polynomial) if polynomial.variables().iter().all(|v| v == x || v == y) => {
            newton_sheets(&polynomial, x, y, point, order)
        }
        Ok(_) | Err(PolynomialError::UnsupportedExpression(_)) => {
            binomial_sheets(&local, x, y, point, order)
        }
        Err(error) => Err(error.into()),
    }
}

fn newton_sheets(
    polynomial: &Polynomial,
    x: &Symbol,
    y: &Symbol,
    [a, b]: [&Expr; 2],
    order: usize,
) -> Result<Vec<SymbolicSeries>, AlgebraicSeriesError> {
    let zero = Q::zero();
    let branches = |precision| {
        puiseux_branches_with_limits(
            polynomial,
            x,
            y,
            [&zero, &zero],
            precision,
            PuiseuxLimits::unbounded(),
        )
    };
    let through = u32::try_from(order).map_err(|_| SymbolicSeriesError::Overflow)?;
    let mut leaves = branches(through)?;
    let index = leaves
        .iter()
        .map(|leaf| leaf.ramification_index())
        .max()
        .unwrap_or(1);
    if leaves.iter().any(|leaf| leaf.ramification_index() == 0) {
        return Err(AlgebraicSeriesError::VerticalComponent);
    }
    if index > 1 && through != 0 {
        leaves = branches(
            index
                .checked_mul(through)
                .ok_or(SymbolicSeriesError::Overflow)?,
        )?;
    }
    let mut sheets = Vec::new();
    for leaf in leaves {
        let e = leaf.ramification_index();
        for k in 0..e {
            crate::check_cancelled()?;
            let mut terms = constant_term(b);
            // x-a = t^e exactly. Substitute t = zeta_e^k (x-a)^(1/e).
            for (n, coefficient) in leaf.y_terms().take_while(|(n, _)| *n <= through * e) {
                crate::check_cancelled()?;
                let degree = Q::new(n.into(), e.into());
                let phase = root_of_unity(u64::from(n) * u64::from(k), e.into());
                terms.push((degree, coefficient.to_expr() * phase));
            }
            let conditions = a
                .domain_conditions()
                .iter()
                .chain(b.domain_conditions())
                .cloned()
                .collect();
            sheets.push(SymbolicSeries::new(x, a, order, terms, conditions));
        }
    }
    Ok(sheets)
}

fn binomial_sheets(
    local: &Expr,
    x: &Symbol,
    y: &Symbol,
    [a, b]: [&Expr; 2],
    order: usize,
) -> Result<Vec<SymbolicSeries>, AlgebraicSeriesError> {
    let coefficients = SymbolicExpansion::new(y, |v, s| v.as_symbol() == Some(s), Expr::is_zero)
        .polynomial(local)?;
    let Some((&n, unit)) = coefficients.last_key_value() else {
        return Err(AlgebraicSeriesError::ParameterField);
    };
    if n == 0 || coefficients.len() != 2 || unit.contains_symbol(x) {
        return Err(AlgebraicSeriesError::ParameterField);
    }
    let constant = coefficients
        .get(&0)
        .ok_or(AlgebraicSeriesError::ParameterField)?;
    let radicand = -constant * Expr::pow(unit.clone(), -1)?;
    let displacement = HashMap::from([(x.clone(), Expr::from(x) - a)]);
    let original = substitute_symbols(&radicand, &displacement, |name, args| {
        Ok(Expr::apply(name, args))
    })?;
    let root = Expr::pow_rational(original, Q::new(BigInt::one(), n.into()))?;
    let seed = puiseux_series_at(&root, x, a, order)?;
    if !seed.coefficient(0).is_some_and(|c| c.is_zero())
        || seed.terms().first().is_some_and(|(p, _)| p < &Q::zero())
    {
        return Err(CurveError::InvalidInput("point is not on the curve").into());
    }
    let mut sheets = Vec::new();
    sheets
        .try_reserve_exact(n)
        .map_err(|_| SymbolicSeriesError::Overflow)?;
    for k in 0..n {
        crate::check_cancelled()?;
        sheets.push(seed.lift_sheet(b, &root_of_unity(k as u64, n as u64))?);
    }
    Ok(sheets)
}

fn constant_term(value: &Expr) -> Vec<(Q, Expr)> {
    if value.is_zero() {
        Vec::new()
    } else {
        vec![(Q::zero(), value.clone())]
    }
}

fn root_of_unity(power: u64, order: u64) -> Expr {
    let k = power % order;
    if k == 0 {
        return Expr::integer(1);
    }
    let phase = Q::new(BigInt::from(k) * 2, order.into());
    let angle = Expr::from_normalized_rational(phase) * Expr::exact_constant(ExactConstant::Pi);
    trig_value("cos", &angle)
        + Expr::exact_constant(ExactConstant::ImaginaryUnit) * trig_value("sin", &angle)
}
