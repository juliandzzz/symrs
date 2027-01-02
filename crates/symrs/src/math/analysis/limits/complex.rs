//! Complex rays reduced to two certified real limits with a common source domain.

use std::collections::{BTreeSet, HashMap};

use num_rational::BigRational;
use num_traits::Zero;

use crate::math::complex::RiemannPoint;
use crate::math::elementary_simplification::exact_trig_value;
use crate::math::{GaussianRational, complex_im, complex_re};
use crate::{
    Assumptions, DomainCondition, ExactConstant, Expr, ExprView, Predicate, Symbol, substitute,
};

use super::quotient::{ComputationError, quotient_form};
use super::{
    CertifiedLimit, GeneralLimitOutcome, LimitDirection, LimitError, LimitLimits, LimitTarget,
    LimitValue, limit_at, validate_limits,
};

/// The two real certificates for a single ray. In particular, differing signed
/// infinities remain distinguishable from a bounded oscillation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ComplexLimit {
    /// Limit of the real part along the ray.
    pub real: GeneralLimitOutcome,
    /// Limit of the imaginary coefficient along the same ray.
    pub imaginary: GeneralLimitOutcome,
}

impl ComplexLimit {
    /// Reassembles the exact expression only when both components converge finitely.
    #[must_use]
    pub fn finite_value(&self) -> Option<Expr> {
        let finite = |outcome: &GeneralLimitOutcome| match outcome {
            GeneralLimitOutcome::Certified(CertifiedLimit {
                value: LimitValue::Finite(value),
                ..
            }) => Some(value.clone()),
            _ => None,
        };
        Some(
            finite(&self.real)?
                + Expr::exact_constant(ExactConstant::ImaginaryUnit) * finite(&self.imaginary)?,
        )
    }

    fn unavailable(outcome: GeneralLimitOutcome) -> Self {
        Self {
            real: outcome.clone(),
            imaginary: outcome,
        }
    }
}

/// Limit on `z = point + direction*t` as `t → 0+`, or `z = direction*t` as
/// `t → +∞`. This is a directional result, not a path-independence claim.
/// Rational expressions, conjugation, the radial modulus and decomposable
/// elementary heads use exact Cartesian projections. Unresolved projections
/// and unsupported branch conditions are never assumed real.
pub fn complex_limit_at(
    expression: &Expr,
    variable: &Symbol,
    point: &RiemannPoint,
    direction: &GaussianRational,
    limits: LimitLimits,
) -> Result<ComplexLimit, LimitError> {
    validate_limits(limits)?;
    if direction.is_zero() {
        return Err(LimitError::ZeroDirection);
    }
    let length = Expr::pow_rational(
        Expr::from_normalized_rational(direction.norm_squared()),
        BigRational::new(1.into(), 2.into()),
    )?;
    on_ray(
        expression,
        variable,
        point,
        direction.to_expr(),
        length,
        Assumptions::new(),
        limits,
    )
}

/// Limit on the unit ray with real angle `theta` in radians. A symbolic angle
/// denotes a fixed real parameter independent of the approach variable.
/// The direction stays exact as `cos(theta) + I sin(theta)`.
pub fn complex_limit_at_angle(
    expression: &Expr,
    variable: &Symbol,
    point: &RiemannPoint,
    theta: &Expr,
    limits: LimitLimits,
) -> Result<ComplexLimit, LimitError> {
    validate_limits(limits)?;
    if theta.node_count() > limits.max_expression_nodes {
        return Ok(ComplexLimit::unavailable(
            GeneralLimitOutcome::ResourceLimit,
        ));
    }
    let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
    let mut facts = Assumptions::new();
    if theta.contains_symbol(variable)
        || theta.subexprs().any(|e| e == &i)
        || facts.assume(Predicate::Real(theta.clone()), true).is_err()
    {
        return Ok(ComplexLimit::unavailable(GeneralLimitOutcome::Unsupported));
    }
    let value =
        |head| exact_trig_value(head, theta).unwrap_or_else(|| Expr::apply(head, [theta.clone()]));
    let direction = (value("cos") + i * value("sin"))
        .with_conditions(theta.domain_conditions().iter().cloned());
    on_ray(
        expression,
        variable,
        point,
        direction,
        Expr::integer(1),
        facts,
        limits,
    )
}

fn on_ray(
    expression: &Expr,
    variable: &Symbol,
    point: &RiemannPoint,
    direction: Expr,
    length: Expr,
    mut facts: Assumptions,
    limits: LimitLimits,
) -> Result<ComplexLimit, LimitError> {
    if expression.node_count() > limits.max_expression_nodes {
        return Ok(ComplexLimit::unavailable(
            GeneralLimitOutcome::ResourceLimit,
        ));
    }
    let t = Expr::from(variable);
    let (origin, target) = match point {
        RiemannPoint::Finite(point) => (
            point.to_expr(),
            LimitTarget::AtRational {
                point: BigRational::zero(),
                direction: LimitDirection::Right,
            },
        ),
        RiemannPoint::Infinity => (Expr::integer(0), LimitTarget::PositiveInfinity),
    };
    facts
        .assume(Predicate::positive(t.clone()), true)
        .expect("fresh positive parameter");
    let radius = &t - &origin;
    let coordinate = origin + &direction * &t;
    let mut replacements = HashMap::from([(t.clone(), coordinate)]);
    for node in expression.subexprs() {
        crate::check_cancelled()?;
        match node.view() {
            ExprView::Function {
                function,
                args: [argument],
            } if matches!(function.name(), "abs" | "Abs") && argument == &radius => {
                replacements.insert(node.clone(), &length * &t);
            }
            ExprView::RationalPow { .. } if node.contains_symbol(variable) => {
                return Ok(ComplexLimit::unavailable(GeneralLimitOutcome::Unsupported));
            }
            _ => {}
        }
    }
    let source = substitute(expression, &replacements)?
        .with_conditions(direction.domain_conditions().iter().cloned());
    let projections = cartesian_quotient(&source, &facts, limits);
    crate::check_cancelled()?;
    let (real, imaginary) = match projections {
        Ok(parts) => parts,
        Err(ComputationError::Unsupported) => {
            return Ok(ComplexLimit::unavailable(GeneralLimitOutcome::Unsupported));
        }
        Err(ComputationError::ResourceLimit) => {
            return Ok(ComplexLimit::unavailable(
                GeneralLimitOutcome::ResourceLimit,
            ));
        }
    };
    Ok(ComplexLimit {
        real: limit_at(&real, variable, target.clone(), limits)?,
        imaginary: limit_at(&imaginary, variable, target, limits)?,
    })
}

fn cartesian_quotient(
    source: &Expr,
    facts: &Assumptions,
    limits: LimitLimits,
) -> Result<(Expr, Expr), ComputationError> {
    if source.node_count() > limits.max_expression_nodes {
        return Err(ComputationError::ResourceLimit);
    }
    // A complex denominator is nonzero iff its squared norm is nonzero.
    // Transport even guards on cancelled factors to both projections.
    let mut guards = BTreeSet::new();
    for node in source.subexprs() {
        for guard in node.domain_conditions() {
            crate::check_cancelled().map_err(|_| ComputationError::ResourceLimit)?;
            let DomainCondition::NonZero(argument) = guard else {
                return Err(ComputationError::Unsupported);
            };
            let (re, im) = project(&argument.without_conditions(), facts)?;
            guards.insert(DomainCondition::NonZero(&re * &re + &im * &im));
        }
    }
    let form = quotient_form(&source.without_conditions(), limits)?;
    let (a, b) = project(&form.numerator, facts)?;
    let (c, d) = project(&form.denominator, facts)?;
    let norm = &c * &c + &d * &d;
    let inverse = Expr::pow(norm, -1).map_err(|_| ComputationError::Unsupported)?;
    let real = (&a * &c + &b * &d) * &inverse;
    let imaginary = (&b * &c - &a * &d) * inverse;
    Ok((
        real.with_conditions(guards.iter().cloned()),
        imaginary.with_conditions(guards),
    ))
}

fn project(expression: &Expr, facts: &Assumptions) -> Result<(Expr, Expr), ComputationError> {
    let real = complex_re(expression, Some(facts));
    let imaginary = complex_im(expression, Some(facts));
    for part in [&real, &imaginary] {
        if part.subexprs().any(|e| matches!(e.view(), ExprView::Function { function, .. } if matches!(function.name(), "Re" | "Im" | "I"))) {
            return Err(ComputationError::Unsupported);
        }
    }
    Ok((real, imaginary))
}
