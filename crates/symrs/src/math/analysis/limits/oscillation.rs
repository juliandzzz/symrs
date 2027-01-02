//! Cluster intervals for a single real harmonic with a Laurent pole in its phase.

use num_rational::BigRational;
use num_traits::{Signed, Zero};

use crate::math::{LaurentError, laurent_series};
use crate::{Expr, ExprView, Symbol};

use super::domain::{Side, expression_domain_conditions};
use super::local::limit_one_side;
use super::quotient::ComputationError;
use super::{CertifiedLimit, LimitCertificateEvidence, LimitLimits, LimitOutcome, LimitValue};

/// Exact closed interval of subsequential limits, not merely an enclosure.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AccumBounds {
    /// Least accumulation point.
    pub lower: BigRational,
    /// Greatest accumulation point.
    pub upper: BigRational,
}

impl CertifiedLimit {
    /// Exact cluster interval for a certified bounded oscillation. A two-sided
    /// certificate must establish the same interval on both sides.
    #[must_use]
    pub fn accumulation_bounds(&self) -> Option<&AccumBounds> {
        if self.value != LimitValue::Divergent {
            return None;
        }
        match &self.certificate.evidence {
            LimitCertificateEvidence::TwoSidedNonLimit { left, right } => {
                let bounds = side_bounds(&left.evidence)?;
                (side_bounds(&right.evidence)? == bounds).then_some(bounds)
            }
            evidence => side_bounds(evidence),
        }
    }
}

fn side_bounds(evidence: &LimitCertificateEvidence) -> Option<&AccumBounds> {
    match evidence {
        LimitCertificateEvidence::OscillatoryLaurentPole { bounds, .. } => Some(bounds),
        _ => None,
    }
}

pub(super) fn harmonic_limit(
    expression: &Expr,
    variable: &Symbol,
    side: Side,
    limits: LimitLimits,
) -> Result<Option<(LimitValue, LimitCertificateEvidence)>, ComputationError> {
    let Some((phase, amplitude, center)) = split_harmonic(expression)? else {
        return Ok(None);
    };
    // A real Laurent pole is continuous on a punctured side and crosses every
    // sufficiently distant period. Boundedness alone does not prove this.
    let series = match laurent_series(phase, variable, 0) {
        Ok(series) => series,
        Err(
            LaurentError::OrderLimitExceeded { .. }
            | LaurentError::PowerLimitExceeded { .. }
            | LaurentError::ExpressionLimitExceeded { .. }
            | LaurentError::ExponentLimitExceeded { .. }
            | LaurentError::TermLimitExceeded { .. },
        ) => return Err(ComputationError::ResourceLimit),
        Err(_) => return Ok(None),
    };
    let Some((&leading_order, leading_coefficient)) = series.coefficients().first_key_value()
    else {
        return Ok(None);
    };
    if leading_order >= 0 {
        return Ok(None);
    }
    let finite = |part: &Expr| match limit_one_side(part, variable, side, limits) {
        Ok(LimitOutcome::Finite(value)) => Ok(value.as_rational().cloned()),
        Ok(LimitOutcome::ResourceLimit) | Err(_) => Err(ComputationError::ResourceLimit),
        _ => Ok(None),
    };
    let (Some(amplitude), Some(center)) = (finite(&amplitude)?, finite(&center)?) else {
        return Ok(None);
    };
    let radius = amplitude.abs();
    let bounds = AccumBounds {
        lower: &center - &radius,
        upper: &center + &radius,
    };
    let value = if radius.is_zero() {
        LimitValue::Finite(Expr::from_normalized_rational(center))
    } else {
        LimitValue::Divergent
    };
    let mut conditions = expression_domain_conditions(expression);
    conditions.extend(series.domain_conditions().iter().cloned());
    let evidence = LimitCertificateEvidence::OscillatoryLaurentPole {
        local_side: side.direction(),
        leading_order,
        leading_coefficient: leading_coefficient.clone(),
        expanded_through: series.order(),
        checked_domain_conditions: conditions.into_iter().collect(),
        bounds,
    };
    Ok(Some((value, evidence)))
}

// Split c(h) + a(h) f(g(h)). The two remaining pieces must independently
// have ordinary finite limits; never combine ranges of correlated phases.
fn split_harmonic(expression: &Expr) -> Result<Option<(&Expr, Expr, Expr)>, ComputationError> {
    let terms = match expression.view() {
        ExprView::Add(terms) => terms,
        _ => std::slice::from_ref(expression),
    };
    for (i, term) in terms.iter().enumerate() {
        crate::check_cancelled().map_err(|_| ComputationError::ResourceLimit)?;
        let factors = match term.view() {
            ExprView::Mul(factors) => factors,
            _ => std::slice::from_ref(term),
        };
        for (j, factor) in factors.iter().enumerate() {
            crate::check_cancelled().map_err(|_| ComputationError::ResourceLimit)?;
            if let ExprView::Function {
                function,
                args: [phase],
            } = factor.view()
                && matches!(function.name(), "sin" | "cos")
            {
                let amplitude = Expr::mul(factors[..j].iter().chain(&factors[j + 1..]).cloned());
                let center = Expr::add(terms[..i].iter().chain(&terms[i + 1..]).cloned());
                return Ok(Some((phase, amplitude, center)));
            }
        }
    }
    Ok(None)
}
