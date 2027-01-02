//! Exact local primitives and their continuation to a real interval.
//!
//! Use [`integrate_formal`] for a guarded differential identity. Do not
//! subtract endpoint values of a formal primitive across a chart boundary.

mod analytic;
pub(super) mod binomial;
mod guided;
mod proof;

pub use super::rational::parameters::QuadraticChart;
pub use analytic::*;
pub use guided::{integrate_by_parts, substitute_integral};
pub use proof::{DiffCert, FormalPrimitive, ObstructionWitness};

use super::rational::{integrate_rational, parameters};
use super::risch::{RischLimits, RischOutcome, integrate_prepared};
use super::{fast_path, reduction, structure};
use crate::math::RationalFunctionError;
use crate::math::simplify::trig_identity::trigsimp;
use crate::{Expr, ExprView, RationalFunction, Symbol, check_cancelled};

/// Attempt a local polynomial, affine or chain-rule proof without lowering
/// a differential field. Bitmask dispatch borrows the DAG without allocating;
/// constructing the output, differentiating and lowering polynomials may allocate.
/// A miss does not constitute a negative decision.
#[must_use]
pub fn integrate_fast(integrand: &Expr, variable: &Symbol) -> Option<FormalPrimitive> {
    let expression = fast_path::derive(integrand, variable)?;
    Some(FormalPrimitive::from_fast_path(
        integrand, variable, expression,
    ))
}

/// Try local rules first, then exact rational reduction and the normalized
/// differential tower. Carlson primitives must pass the same derivative check
/// as elementary candidates. Unsupported inputs are not non-elementarity proofs.
pub fn integrate_formal(
    integrand: &Expr,
    variable: &Symbol,
) -> Result<FormalPrimitive, ObstructionWitness> {
    integrate_with_chart(integrand, variable, QuadraticChart::default())
}

/// Choose the sign stratum for an undecided quadratic discriminant. Known
/// signs and exact degeneracies always take precedence over this preference.
pub fn integrate_with_chart(
    integrand: &Expr,
    variable: &Symbol,
    chart: QuadraticChart,
) -> Result<FormalPrimitive, ObstructionWitness> {
    check_cancelled()?;
    if let Some(primitive) = integrate_fast(integrand, variable) {
        // Linearity alone would retain hidden constant log relations in x·c.
        if matches!(integrand.view(), ExprView::Add(_)) && !integrand.is_unguarded_polynomial() {
            let normalized = structure::normalize(integrand, variable)?;
            if normalized.is_zero() {
                return FormalPrimitive::after_normalization(integrand, variable, normalized);
            }
        }
        return Ok(primitive);
    }
    if let Some(chart) = binomial::reduce(integrand, variable)? {
        return Ok(chart.primitive);
    }
    match RationalFunction::from_expr_algebraic(integrand) {
        Ok(function) => {
            let parameters = [function.numerator(), function.denominator()]
                .iter()
                .any(|poly| poly.variables().iter().any(|name| name != variable));
            if !parameters {
                let integral = integrate_rational(&function, variable)?;
                return FormalPrimitive::from_rational(integrand, variable, integral);
            }
            if let Some(candidate) = parameters::primitive(&function, variable, chart)? {
                return FormalPrimitive::certify(integrand, variable, candidate);
            }
        }
        Err(RationalFunctionError::UnsupportedExpression(_)) => {}
        Err(error) => return Err(error.into()),
    }
    let normalized = structure::normalize(integrand, variable)?;
    let candidate = if normalized != *integrand
        && let Some(local) = integrate_fast(&normalized, variable)
    {
        local.into_expression()
    } else if let Ok(primitive) = reduction::integrate_native(&normalized, variable).into_outcome()
    {
        primitive.into_expression()
    } else {
        tower_primitive(&normalized, variable)?
    };
    let primitive = if normalized == *integrand {
        FormalPrimitive::certify(integrand, variable, candidate)?
    } else {
        FormalPrimitive::after_normalization(integrand, variable, candidate)?
    };
    primitive.canonicalized()
}

fn tower_primitive(source: &Expr, variable: &Symbol) -> Result<Expr, ObstructionWitness> {
    check_cancelled()?;
    match integrate_prepared(source, source, variable, RischLimits::default())? {
        RischOutcome::Elementary(expression) | RischOutcome::Special(expression) => Ok(expression),
        RischOutcome::Unsupported(reason) => Err(ObstructionWitness::Unsupported(reason)),
        RischOutcome::ProvablyNonElementary(certificate) => {
            if !certificate.verify()? {
                return Err(ObstructionWitness::UnverifiedDerivative);
            }
            Err(ObstructionWitness::NonElementary {
                conditions: certificate.validity_conditions().to_vec(),
                certificate,
            })
        }
    }
}

impl FormalPrimitive {
    /// Remove additive constants and compress elementary compositions without
    /// discarding guards. Keep the original proof if the proposed display form
    /// cannot itself be certified by exact differentiation.
    pub fn canonicalized(&self) -> Result<Self, ObstructionWitness> {
        check_cancelled()?;
        let candidate = present(self.expression().clone(), self.variable());
        if candidate == *self.expression() {
            return Ok(self.clone());
        }
        match Self::certify(self.integrand(), self.variable(), candidate) {
            Ok(result) => Ok(result),
            Err(_) => {
                check_cancelled()?;
                Ok(self.clone())
            }
        }
    }
}

fn present(expression: Expr, variable: &Symbol) -> Expr {
    let elementary = crate::simplify_elementary(&expression).unwrap_or_else(|_| expression.clone());
    let compact = trigsimp(&elementary);
    let result = match compact.view() {
        ExprView::Add(terms) => Expr::add(
            terms
                .iter()
                .filter(|term| term.contains_symbol(variable))
                .cloned(),
        ),
        _ if !compact.contains_symbol(variable) => Expr::integer(0),
        _ => compact.clone(),
    };
    result.with_conditions(
        expression
            .domain_conditions()
            .iter()
            .chain(compact.domain_conditions())
            .cloned(),
    )
}

#[cfg(test)]
mod tests;
