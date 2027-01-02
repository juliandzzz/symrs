//! Domain validation and evaluation of exact, possibly infinite, bounds.

use num_rational::BigRational;
use num_traits::Signed;

use crate::math::{
    Assumptions, Predicate, PredicateDecision, RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
    REAL_NONNEGATIVE_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE, REAL_POWER_DOMAIN_PREDICATE,
};
use crate::{DomainCondition, Expr, ExprView, Symbol};

use super::domain::Interval;
use super::integral::definite_integral_inner;
use super::primitive::{Primitive, integrate_primitive};
use super::work::{
    ComputationFailure, WorkMeter, check_expression_bounds, estimate_rational_degree,
};
use super::{
    DefiniteIntegralBound, DefiniteIntegralError, DefiniteIntegralLimits,
    DefiniteIntegralUnsupported,
};

/// Integrates over exact real bounds, using separate limits at infinite endpoints.
///
/// Finite bounds can be rational expressions or real radical expressions in
/// parameters. Exact π multiples support complete trigonometric periods.
/// Required parameter domain conditions are preserved. Provably non-increasing bounds are rejected,
/// while symbolically unordered endpoints use the oriented integral after
/// certification between the endpoints in either order. The returned value
/// carries parameter-only source and bound conditions. Assumptions apply to
/// parameters, not to the integration variable over the interval.
///
/// # Errors
/// Returns a distinct error for proved divergence, unsupported or invalid
/// inputs, and exhausted exact work budgets.
pub fn definite_integral_with_bounds(
    integrand: &Expr,
    variable: &Symbol,
    lower: DefiniteIntegralBound<'_>,
    upper: DefiniteIntegralBound<'_>,
    assumptions: &Assumptions,
) -> Result<Expr, DefiniteIntegralError> {
    let limits = DefiniteIntegralLimits::default();
    let mut meter = WorkMeter::new(limits.integration.max_work);
    check_expression_bounds(integrand, limits, &mut meter)?;
    let (interval_conditions, mut guards): (Vec<_>, Vec<_>) = integrand
        .domain_conditions()
        .iter()
        .cloned()
        .partition(|condition| condition_depends_on(condition, variable));
    let mut facts = Assumptions::new();
    for (predicate, truth) in assumptions.facts() {
        if !predicate
            .operands()
            .iter()
            .any(|expr| expr.contains_symbol(variable))
        {
            facts.assume(predicate.clone(), truth)?;
        }
    }
    for guard in &guards {
        if let Some(predicate) = guard_predicate(guard) {
            facts.assume(predicate, true)?;
        }
    }
    if let Some(value) = super::periodic::full_turns(
        integrand,
        variable,
        lower,
        upper,
        &interval_conditions,
        &mut meter,
    )? {
        return Ok(value.with_conditions(guards));
    }
    let mut prepare_bound = |bound| -> Result<_, DefiniteIntegralError> {
        let DefiniteIntegralBound::Finite(value) = bound else {
            return Ok(None);
        };
        if value.contains_symbol(variable) {
            return Err(DefiniteIntegralUnsupported::VariableInBound.into());
        }
        check_expression_bounds(value, limits, &mut meter)?;
        let normalized = if estimate_rational_degree(value, limits, &mut meter)?.is_none()
            || value
                .subexprs()
                .any(|e| e.as_symbol().is_some_and(|s| is_nonreal_symbol(s.name())))
        {
            Some(normalize_radical_bound(
                value,
                &mut facts,
                &mut guards,
                &mut meter,
            )?)
        } else {
            None
        };
        for guard in value.domain_conditions() {
            if let Some(predicate) = guard_predicate(guard) {
                if facts.decide(&predicate) == PredicateDecision::False {
                    return Err(DefiniteIntegralUnsupported::Bounds.into());
                }
                facts.assume(predicate, true)?;
            }
            guards.push(guard.clone());
        }
        Ok(normalized)
    };
    let lower_value = prepare_bound(lower)?;
    let upper_value = prepare_bound(upper)?;
    let lower = lower_value
        .as_ref()
        .map_or(lower, DefiniteIntegralBound::Finite);
    let upper = upper_value
        .as_ref()
        .map_or(upper, DefiniteIntegralBound::Finite);
    let interval = Interval {
        lower,
        upper,
        facts: &facts,
        limits,
    };
    interval.check_order()?;
    let interval_conditions = interval.discharge_variable_signs(interval_conditions, variable)?;
    let source = integrand.without_conditions();
    for integrate in [super::pieces::integrate, semicircle, binomial_integral] {
        if let Some(value) = integrate(
            &source,
            variable,
            &interval,
            &interval_conditions,
            &mut meter,
        )? {
            return Ok(value.with_conditions(guards));
        }
    }
    let value = match Primitive::elementary(integrand, variable, &interval, &mut meter)? {
        Some(primitive) => {
            interval.check_conditions(&interval_conditions, variable, &mut meter)?;
            primitive.evaluate(variable, &interval)?
        }
        None => match (lower, upper) {
            (DefiniteIntegralBound::Finite(lower), DefiniteIntegralBound::Finite(upper))
                if let (Some(lower), Some(upper)) = (lower.as_rational(), upper.as_rational()) =>
            {
                let source = source.with_conditions(interval_conditions);
                definite_integral_inner(&source, variable, lower, upper, limits)?
                    .value()
                    .clone()
            }
            _ => integrate_primitive(
                &source,
                &interval_conditions,
                variable,
                &interval,
                &mut meter,
            )?,
        },
    };
    Ok(value.with_conditions(guards))
}

// Scaling x = r t sends the endpoints to -1 and 1. The real square
// root contributes |r| while the differential contributes the signed r.
fn semicircle(
    source: &Expr,
    variable: &Symbol,
    interval: &Interval<'_>,
    conditions: &[DomainCondition],
    meter: &mut WorkMeter,
) -> Result<Option<Expr>, DefiniteIntegralError> {
    use DefiniteIntegralBound::Finite;
    let (Finite(lower), Finite(upper)) = (interval.lower, interval.upper) else {
        return Ok(None);
    };
    let Some((base, exponent, false)) = bound_radical(source) else {
        return Ok(None);
    };
    let r = upper.without_conditions();
    if exponent != BigRational::new(1.into(), 2.into())
        || lower.without_conditions() != -&r
        || *base != r.pow_i64(2)? - Expr::from(variable).pow_i64(2)?
    {
        return Ok(None);
    }
    // The closed diameter certifies r²-x² >= 0, including both endpoints.
    // Other restrictions (e.g. a hole at x=0) still require interval proof.
    for condition in conditions {
        meter.step()?;
        if let DomainCondition::Predicate { name, args } = condition {
            // A parameter declaration can also occur inside a guard operand.
            // Its obligation is retained separately in the parameter guards.
            let covered = match (name.as_ref(), args.as_ref()) {
                (
                    RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE | REAL_NONNEGATIVE_DOMAIN_PREDICATE,
                    [value],
                ) => value.without_conditions() == *base,
                (crate::math::REAL_RATIONAL_POWER_DOMAIN_PREDICATE, [value, power]) => {
                    value.without_conditions() == *base && power.as_rational() == Some(&exponent)
                }
                _ => false,
            };
            if covered {
                continue;
            }
        }
        interval.check_conditions(std::slice::from_ref(condition), variable, meter)?;
    }
    let radius =
        if interval.facts.decide(&Predicate::nonnegative(r.clone())) == PredicateDecision::True {
            r.clone()
        } else {
            crate::abs(&r)
        };
    Ok(Some(Expr::rational(1, 2)? * crate::pi() * r * radius))
}

// On this chart a,b>0 and x^n>=0, so B=a+b x^n stays strictly
// positive. The logarithmic moment also needs B>1 and x≠0.
fn binomial_integral(
    source: &Expr,
    variable: &Symbol,
    interval: &Interval<'_>,
    conditions: &[DomainCondition],
    meter: &mut WorkMeter,
) -> Result<Option<Expr>, DefiniteIntegralError> {
    use DefiniteIntegralBound::{Finite, PositiveInfinity};
    let Finite(lower) = interval.lower else {
        return Ok(None);
    };
    let Some(chart) = crate::math::cert::binomial::reduce(source, variable)
        .map_err(super::integral::map_formal_error)?
    else {
        return Ok(None);
    };
    let positive = |value: &Expr| {
        interval
            .facts
            .decide(&Predicate::positive(value.without_conditions()))
            == PredicateDecision::True
    };
    if !positive(&chart.offset)
        || !positive(&chart.slope)
        || (chart.degree.bit(0) && !interval.nonnegative())
        || (chart.inverse_moment
            && (!positive(lower) || matches!(interval.upper, Finite(upper) if !positive(upper))))
    {
        return Ok(None);
    }
    let nonzero_base = DomainCondition::canonical_nonzero(&chart.base);
    for condition in conditions {
        meter.step()?;
        let same_base = |e: &Expr| e.without_conditions() == chart.base;
        let covered = match condition {
            DomainCondition::NonZero(_) => nonzero_base.contains(condition),
            DomainCondition::Predicate { name, args } => match (name.as_ref(), args.as_ref()) {
                (
                    RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE
                    | REAL_NONNEGATIVE_DOMAIN_PREDICATE
                    | REAL_POSITIVE_DOMAIN_PREDICATE,
                    [base],
                ) => same_base(base),
                (crate::math::REAL_RATIONAL_POWER_DOMAIN_PREDICATE, [base, power]) => {
                    same_base(base) && power.as_rational().is_some()
                }
                _ => false,
            },
        };
        if !covered {
            interval.check_conditions(std::slice::from_ref(condition), variable, meter)?;
        }
    }
    let primitive = Primitive::Expression(chart.primitive.expression().without_conditions());
    if let PositiveInfinity = interval.upper {
        let Some(limit) = chart.positive_limit()? else {
            return Ok(None);
        };
        let start = primitive.endpoint(
            interval.lower,
            super::DefiniteIntegralEndpoint::Lower,
            variable,
            interval,
        )?;
        return Ok(Some(limit.without_conditions() - start));
    }
    Ok(Some(primitive.evaluate(variable, interval)?))
}

fn normalize_radical_bound(
    value: &Expr,
    facts: &mut Assumptions,
    guards: &mut Vec<DomainCondition>,
    meter: &mut WorkMeter,
) -> Result<Expr, DefiniteIntegralError> {
    meter.step()?;
    let (base, exponent, positive_base) = match value.view() {
        ExprView::Rational(_) => return Ok(value.clone()),
        ExprView::Symbol(symbol) if !is_nonreal_symbol(symbol.name()) => return Ok(value.clone()),
        ExprView::Add(terms) | ExprView::Mul(terms) => {
            let children = terms
                .iter()
                .map(|term| normalize_radical_bound(term, facts, guards, meter))
                .collect::<Result<Vec<_>, _>>()?;
            return Ok(if matches!(value.view(), ExprView::Add(_)) {
                Expr::add(children)
            } else {
                Expr::mul(children)
            });
        }
        ExprView::Pow { base, exponent } => {
            let base = normalize_radical_bound(base, facts, guards, meter)?;
            if !exponent.is_positive() {
                require_nonzero_bound(&base, facts, guards)?;
            }
            return Ok(Expr::pow(base, exponent.clone())?);
        }
        _ => bound_radical(value).ok_or(DefiniteIntegralUnsupported::Bounds)?,
    };
    let base = normalize_radical_bound(base, facts, guards, meter)?;
    let predicate = if positive_base || (even_denominator(&exponent) && !exponent.is_positive()) {
        Some(REAL_POSITIVE_DOMAIN_PREDICATE)
    } else if even_denominator(&exponent) {
        Some(RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE)
    } else {
        None
    };
    if let Some(predicate) = predicate {
        require_bound_guard(
            DomainCondition::predicate(predicate, [base.clone()]),
            facts,
            guards,
        )?;
    } else if !exponent.is_positive() {
        require_nonzero_bound(&base, facts, guards)?;
    }
    Ok(Expr::pow_rational(base, exponent)?)
}

fn is_nonreal_symbol(name: &str) -> bool {
    matches!(name, "I" | "Infinity" | "NaN")
}

fn bound_radical(value: &Expr) -> Option<(&Expr, BigRational, bool)> {
    match value.view() {
        ExprView::RationalPow { base, exponent } => Some((base, exponent.clone(), false)),
        ExprView::Function { function, args } => match (function.name(), args) {
            ("sqrt" | "Sqrt", [base]) => Some((base, BigRational::new(1.into(), 2.into()), false)),
            ("real_power", [base, exponent]) => Some((base, exponent.as_rational()?.clone(), true)),
            _ => None,
        },
        _ => None,
    }
}

fn require_nonzero_bound(
    value: &Expr,
    facts: &mut Assumptions,
    guards: &mut Vec<DomainCondition>,
) -> Result<(), DefiniteIntegralError> {
    if let Some((base, exponent, positive_base)) = bound_radical(value) {
        if positive_base || even_denominator(&exponent) {
            return require_bound_guard(
                DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [base.clone()]),
                facts,
                guards,
            );
        }
        return require_nonzero_bound(base, facts, guards);
    }
    match value.view() {
        ExprView::Mul(factors) => {
            for factor in factors {
                require_nonzero_bound(factor, facts, guards)?;
            }
            Ok(())
        }
        ExprView::Pow { base, .. } => require_nonzero_bound(base, facts, guards),
        _ => require_bound_guard(DomainCondition::NonZero(value.clone()), facts, guards),
    }
}

fn require_bound_guard(
    guard: DomainCondition,
    facts: &mut Assumptions,
    guards: &mut Vec<DomainCondition>,
) -> Result<(), DefiniteIntegralError> {
    let predicate = guard_predicate(&guard).expect("bound grammar adds supported real predicates");
    match facts.decide(&predicate) {
        PredicateDecision::False => Err(DefiniteIntegralUnsupported::Bounds.into()),
        PredicateDecision::True => Ok(()),
        PredicateDecision::Unknown => {
            facts.assume(predicate, true)?;
            guards.push(guard);
            Ok(())
        }
    }
}

fn even_denominator(exponent: &BigRational) -> bool {
    !exponent.denom().bit(0)
}

fn condition_depends_on(condition: &DomainCondition, variable: &Symbol) -> bool {
    match condition {
        DomainCondition::NonZero(argument) => argument.contains_symbol(variable),
        DomainCondition::Predicate { args, .. } => args
            .iter()
            .any(|argument| argument.contains_symbol(variable)),
    }
}

fn guard_predicate(condition: &DomainCondition) -> Option<Predicate> {
    match condition {
        DomainCondition::NonZero(value) => Some(Predicate::not_equal(
            value.without_conditions(),
            Expr::integer(0),
        )),
        DomainCondition::Predicate { name, args } => match (name.as_ref(), args.as_ref()) {
            (REAL_POWER_DOMAIN_PREDICATE, [value, _])
            | (REAL_POSITIVE_DOMAIN_PREDICATE | "real.positive", [value]) => {
                Some(Predicate::positive(value.without_conditions()))
            }
            (
                REAL_NONNEGATIVE_DOMAIN_PREDICATE | RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
                [value],
            ) => Some(Predicate::nonnegative(value.without_conditions())),
            ("real.negative", [value]) => Some(Predicate::negative(value.without_conditions())),
            ("real.nonpositive", [value]) => {
                Some(Predicate::nonpositive(value.without_conditions()))
            }
            ("real.zero", [value]) => Some(Predicate::equal(
                value.without_conditions(),
                Expr::integer(0),
            )),
            ("real.nonzero", [value]) => Some(Predicate::not_equal(
                value.without_conditions(),
                Expr::integer(0),
            )),
            ("algebra.equal", [left, right]) => Some(Predicate::equal(
                left.without_conditions(),
                right.without_conditions(),
            )),
            ("algebra.not_equal", [left, right]) => Some(Predicate::not_equal(
                left.without_conditions(),
                right.without_conditions(),
            )),
            _ => None,
        },
    }
}

impl From<ComputationFailure> for DefiniteIntegralError {
    fn from(error: ComputationFailure) -> Self {
        match error {
            ComputationFailure::Divergent(reason) => Self::Divergent(reason),
            ComputationFailure::Unsupported(reason) => Self::Unsupported(reason),
            ComputationFailure::ResourceLimit(limit) => Self::ResourceLimit(limit),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::substitute;
    use std::collections::HashMap;

    #[test]
    fn reciprocal_radical_bound_preserves_strict_parameter_domain() {
        let x = Expr::symbol("x");
        let u = Expr::symbol("u");
        let lower = Expr::integer(0);
        let positive = Predicate::positive(u.clone());
        let domain = DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [u.clone()]);
        let mut positive_facts = Assumptions::new();
        positive_facts.assume(positive, true).unwrap();
        for upper in [
            Expr::pow_rational(u.clone(), BigRational::new((-1).into(), 2.into())).unwrap(),
            Expr::pow(Expr::apply("sqrt", [u.clone()]), -1).unwrap(),
        ] {
            for (facts, needs_guard) in [(&Assumptions::new(), true), (&positive_facts, false)] {
                let result = definite_integral_with_bounds(
                    &Expr::pow(x.clone(), 2).unwrap(),
                    x.as_symbol().unwrap(),
                    DefiniteIntegralBound::Finite(&lower),
                    DefiniteIntegralBound::Finite(&upper),
                    facts,
                )
                .unwrap();
                if needs_guard {
                    assert!(
                        result.domain_conditions().contains(&domain)
                            || result
                                .domain_conditions()
                                .contains(&DomainCondition::NonZero(u.clone()))
                    );
                }
                let value = substitute(
                    &result.without_conditions(),
                    &HashMap::from([(u.clone(), Expr::integer(4))]),
                )
                .unwrap();
                assert_eq!(
                    crate::math::simplify_elementary(&value)
                        .unwrap()
                        .without_conditions(),
                    Expr::rational(1, 24).unwrap()
                );
            }
        }
    }

    #[test]
    fn radical_bound_supports_endpoint_arctangent_and_square_root_primitive() {
        use DefiniteIntegralBound::Finite;
        let x = Expr::symbol("x");
        let u = Expr::symbol("u");
        let upper = Expr::pow_rational(u.clone(), BigRational::new((-1).into(), 2.into())).unwrap();
        let lower = Expr::integer(0);
        let rational = Expr::pow(Expr::integer(1) + Expr::pow(x.clone(), 2).unwrap(), -1).unwrap();
        let radical = Expr::pow_rational(x.clone(), BigRational::new(1.into(), 2.into())).unwrap();
        let values = HashMap::from([(u, Expr::integer(16))]);
        for (source, expected) in [
            (rational, Expr::arctan(Expr::rational(1, 4).unwrap())),
            (radical, Expr::rational(1, 12).unwrap()),
        ] {
            let result = definite_integral_with_bounds(
                &source,
                x.as_symbol().unwrap(),
                Finite(&lower),
                Finite(&upper),
                &Assumptions::new(),
            )
            .unwrap();
            assert_eq!(
                substitute(&result.without_conditions(), &values)
                    .unwrap()
                    .without_conditions(),
                expected
            );
        }
    }

    #[test]
    fn nonreal_radical_and_complex_bounds_are_rejected() {
        use DefiniteIntegralBound::Finite;
        let x = Expr::symbol("x");
        let reversed =
            Expr::pow_rational(Expr::symbol("u"), BigRational::new((-1).into(), 2.into())).unwrap();
        for upper in [Expr::apply("sqrt", [Expr::integer(-1)]), Expr::symbol("I")] {
            assert!(matches!(
                definite_integral_with_bounds(
                    &x,
                    x.as_symbol().unwrap(),
                    Finite(&Expr::integer(0)),
                    Finite(&upper),
                    &Assumptions::new()
                ),
                Err(DefiniteIntegralError::Unsupported(
                    DefiniteIntegralUnsupported::Bounds
                ))
            ));
        }
        assert!(matches!(
            definite_integral_with_bounds(
                &x,
                x.as_symbol().unwrap(),
                Finite(&reversed),
                Finite(&Expr::integer(0)),
                &Assumptions::new()
            ),
            Err(DefiniteIntegralError::Unsupported(
                DefiniteIntegralUnsupported::InvalidInterval
            ))
        ));
    }
}
