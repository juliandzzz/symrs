//! Affine absolute values and Frullani dilation differences on the positive ray.

use std::collections::HashMap;

use num_rational::BigRational;
use num_traits::{Signed, Zero};

use crate::math::{
    GeneralLimitOutcome, LimitDirection, LimitLimits, LimitTarget, LimitValue, Predicate,
    PredicateDecision, differentiate, limit_at_with_assumptions,
};
use crate::{DomainCondition, Expr, ExprView, Symbol, abs, ln, substitute};

use super::domain::Interval;
use super::work::WorkMeter;
use super::{
    DefiniteIntegralBound::{Finite, PositiveInfinity},
    DefiniteIntegralEndpoint, DefiniteIntegralError, DefiniteIntegralResourceLimit,
    DefiniteIntegralUnsupported,
};

pub(super) fn integrate(
    source: &Expr,
    variable: &Symbol,
    interval: &Interval<'_>,
    conditions: &[DomainCondition],
    meter: &mut WorkMeter,
) -> Result<Option<Expr>, DefiniteIntegralError> {
    match (interval.lower, interval.upper) {
        (Finite(lower), Finite(upper)) => {
            let (scale, body) = split_scale(source, variable);
            let ExprView::Function {
                function,
                args: [line],
            } = body.view()
            else {
                return Ok(None);
            };
            if !matches!(function.name(), "Abs" | "abs") || !line.is_unguarded_polynomial() {
                return Ok(None);
            }
            let slope = differentiate(line, variable)
                .map_err(|_| DefiniteIntegralUnsupported::Integrand)?;
            if slope.contains_symbol(variable)
                || slope.is_zero()
                || line.free_symbols_iter().any(|s| {
                    s != variable
                        && interval.facts.decide(&Predicate::Real(Expr::from(s)))
                            != PredicateDecision::True
                })
            {
                return Ok(None);
            }
            interval.check_conditions(conditions, variable, meter)?;
            // u |u| / (2 u′) joins the two quadratic primitives at u = 0,
            // so no ordering assumption about the breakpoint is needed.
            let endpoint = |point: &Expr| -> Result<Expr, DefiniteIntegralError> {
                let u = substitute(
                    line,
                    &HashMap::from([(Expr::from(variable), point.without_conditions())]),
                )?;
                let magnitude = if interval.facts.decide(&Predicate::nonnegative(u.clone()))
                    == PredicateDecision::True
                {
                    u.clone()
                } else if interval.facts.decide(&Predicate::nonpositive(u.clone()))
                    == PredicateDecision::True
                {
                    -&u
                } else {
                    abs(&u)
                };
                Ok(u * magnitude)
            };
            Ok(Some(
                scale * (endpoint(upper)? - endpoint(lower)?).div(&(2 * slope))?,
            ))
        }
        (Finite(zero), PositiveInfinity) if zero.is_zero() => {
            frullani(source, variable, interval, conditions, meter)
        }
        _ => Ok(None),
    }
}

fn split_scale(expr: &Expr, variable: &Symbol) -> (Expr, Expr) {
    let ExprView::Mul(factors) = expr.view() else {
        return (Expr::integer(1), expr.clone());
    };
    let (constant, dependent): (Vec<_>, Vec<_>) = factors
        .iter()
        .cloned()
        .partition(|factor| !factor.contains_symbol(variable));
    (
        Expr::mul(constant),
        Expr::mul(dependent).without_conditions(),
    )
}

fn frullani(
    source: &Expr,
    variable: &Symbol,
    interval: &Interval<'_>,
    conditions: &[DomainCondition],
    meter: &mut WorkMeter,
) -> Result<Option<Expr>, DefiniteIntegralError> {
    let ExprView::Mul(factors) = source.view() else {
        return Ok(None);
    };
    if !factors.iter().any(|f| matches!(f.view(), ExprView::Pow { base, exponent } if base.as_symbol() == Some(variable) && exponent == &(-1).into())) {
        return Ok(None);
    }
    let numerator = (source * Expr::from(variable)).without_conditions();
    let (scale, difference) = split_scale(&numerator, variable);
    let ExprView::Add([left, right]) = difference.view() else {
        return Ok(None);
    };
    let Some((a, first)) = dilation(left, variable, interval, meter)? else {
        return Ok(None);
    };
    let Some((b, second)) = dilation(right, variable, interval, meter)? else {
        return Ok(None);
    };
    // A factor such as 2 in 2x/(1+2x) belongs to the dilation, not
    // the outer weight. Split off common constants only after rescaling.
    let (weight, profile) = split_scale(&first, variable);
    let (other, shifted) = split_scale(&second, variable);
    if weight != -other || profile != shifted || !continuous(&profile, variable, interval, meter)? {
        return Ok(None);
    }
    // The theorem uses ε < x < R. Only the denominator x itself is
    // discharged by that open interval, not unrelated source restrictions.
    for condition in conditions {
        meter.step()?;
        if let DomainCondition::NonZero(argument) = condition
            && argument.as_symbol() == Some(variable)
        {
            interval.check_conditions(argument.domain_conditions(), variable, meter)?;
        } else {
            interval.check_conditions(std::slice::from_ref(condition), variable, meter)?;
        }
    }
    // After substituting t = ax and t = bx only [aε,bε] and [aR,bR]
    // remain. Finite limits give (F(0+) − F(∞)) log(b/a).
    let Some(start) = finite_limit(
        &profile,
        variable,
        interval,
        DefiniteIntegralEndpoint::Lower,
    )?
    else {
        return Ok(None);
    };
    let Some(end) = finite_limit(
        &profile,
        variable,
        interval,
        DefiniteIntegralEndpoint::Upper,
    )?
    else {
        return Ok(None);
    };
    let (weight, a, b) = if weight.as_rational().is_some_and(Signed::is_negative) {
        (-weight, b, a)
    } else {
        (weight, a, b)
    };
    Ok(Some(
        scale * weight * (start - end) * ln(b.div(&a)?.without_conditions()),
    ))
}

// A linear occurrence proposes the scale. Equality of the complete
// rescaled expressions, not equality of selected arguments, proves the match.
fn dilation(
    term: &Expr,
    variable: &Symbol,
    interval: &Interval<'_>,
    meter: &mut WorkMeter,
) -> Result<Option<(Expr, Expr)>, DefiniteIntegralError> {
    for node in term.subexprs() {
        meter.step()?;
        if !matches!(node.view(), ExprView::Mul(items) if items.iter().any(|item| item.as_symbol() == Some(variable)))
        {
            continue;
        }
        let (rate, argument) = split_scale(node, variable);
        if argument.as_symbol() != Some(variable) {
            continue;
        }
        let rate = if interval.facts.decide(&Predicate::positive(rate.clone()))
            == PredicateDecision::True
        {
            rate
        } else if interval.facts.decide(&Predicate::negative(rate.clone()))
            == PredicateDecision::True
        {
            -rate
        } else {
            return Ok(None);
        };
        let x = Expr::from(variable);
        let substitution = HashMap::from([(x.clone(), x.div(&rate)?)]);
        return Ok(Some((
            rate,
            substitute(term, &substitution)?.without_conditions(),
        )));
    }
    Ok(Some((Expr::integer(1), term.clone())))
}

fn continuous(
    profile: &Expr,
    variable: &Symbol,
    interval: &Interval<'_>,
    meter: &mut WorkMeter,
) -> Result<bool, DefiniteIntegralError> {
    for node in profile.subexprs() {
        meter.step()?;
        match node.view() {
            ExprView::Rational(_) | ExprView::Add(_) | ExprView::Mul(_) => {}
            ExprView::Symbol(symbol) if symbol == variable => {}
            ExprView::Pow { base, exponent } => {
                if exponent.is_negative() && base.as_symbol() != Some(variable) {
                    interval.check_conditions(
                        &[DomainCondition::NonZero(base.clone())],
                        variable,
                        meter,
                    )?;
                }
            }
            ExprView::Function {
                function,
                args: [_],
            } if matches!(
                function.name(),
                "exp" | "sin" | "cos" | "ArcTan" | "abs" | "Abs"
            ) => {}
            _ => return Ok(false),
        }
    }
    Ok(true)
}

fn finite_limit(
    profile: &Expr,
    variable: &Symbol,
    interval: &Interval<'_>,
    endpoint: DefiniteIntegralEndpoint,
) -> Result<Option<Expr>, DefiniteIntegralError> {
    let target = match endpoint {
        DefiniteIntegralEndpoint::Lower => LimitTarget::AtRational {
            point: BigRational::zero(),
            direction: LimitDirection::Right,
        },
        DefiniteIntegralEndpoint::Upper => LimitTarget::PositiveInfinity,
    };
    let limits = LimitLimits::default()
        .with_max_expression_nodes(interval.limits.integration.max_expression_nodes);
    match limit_at_with_assumptions(profile, variable, target, limits, interval.facts)? {
        GeneralLimitOutcome::Certified(result) => match result.value {
            LimitValue::Finite(value) if !value.contains_symbol(variable) => Ok(Some(value)),
            _ => Ok(None),
        },
        GeneralLimitOutcome::ResourceLimit => {
            Err(DefiniteIntegralResourceLimit::EndpointLimit { endpoint }.into())
        }
        _ => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::integrate_interval;
    use crate::{exp, sin};

    #[test]
    fn affine_absolute_value_at_and_between_bounds() {
        let var = Symbol::new("x");
        let x = Expr::from(&var);
        for (line, lo, hi, twice_area) in [
            (x.clone(), 0, 1, 1),
            (-&x, -1, 0, 1),
            (&x - 1, 0, 2, 2),
            (1 - 2 * &x, -1, 3, 17),
            (3 * &x + 2, 0, 2, 20),
        ] {
            for head in ["Abs", "abs"] {
                let source = Expr::apply(head, [line.clone()]);
                let value = integrate_interval(
                    &source,
                    &var,
                    Finite(&Expr::integer(lo)),
                    Finite(&Expr::integer(hi)),
                )
                .unwrap();
                assert_eq!(value, Expr::rational(twice_area, 2).unwrap());
            }
        }
    }

    #[test]
    fn frullani_keeps_only_the_parameter_guard() {
        let var = Symbol::new("x");
        let x = Expr::from(&var);
        let a = Expr::symbol("a");
        let source = a.div(&a).unwrap() * (exp(-&x) - exp(-2 * &x)).div(&x).unwrap();
        let value = integrate_interval(&source, &var, Finite(&0.into()), PositiveInfinity).unwrap();
        assert_eq!(value.without_conditions(), ln(Expr::integer(2)));
        assert_eq!(value.domain_conditions(), &[DomainCondition::NonZero(a)]);
        assert!(!value.contains_symbol(&var));
    }

    #[test]
    fn frullani_checks_the_entire_profile_and_pulls_out_constants() {
        let var = Symbol::new("x");
        let x = Expr::from(&var);
        let reciprocal = |arg: Expr| (arg + 1).pow_i64(-1).unwrap();
        let profile = |arg: Expr| exp(-&arg) * crate::cos(arg);
        for difference in [
            reciprocal(2 * &x) - reciprocal(5 * &x),
            profile(2 * &x) - profile(5 * &x),
        ] {
            let source = 3 * difference.div(&x).unwrap();
            let value =
                integrate_interval(&source, &var, Finite(&0.into()), PositiveInfinity).unwrap();
            assert_eq!(value, 3 * ln(Expr::rational(5, 2).unwrap()));
        }
    }

    #[test]
    fn interval_rules_do_not_remove_unrelated_holes() {
        let var = Symbol::new("x");
        let x = Expr::from(&var);
        let hole = DomainCondition::NonZero(&x - 1);
        let source = abs(&x - 1).with_domain_condition(hole.clone());
        assert!(integrate_interval(&source, &var, Finite(&0.into()), Finite(&2.into())).is_err());
        let source = (exp(-&x) - exp(-2 * &x))
            .div(&x)
            .unwrap()
            .with_domain_condition(hole);
        assert!(integrate_interval(&source, &var, Finite(&0.into()), PositiveInfinity).is_err());
    }

    #[test]
    fn rejects_non_dilations_unproved_rates_poles_and_missing_limits() {
        let var = Symbol::new("x");
        let x = Expr::from(&var);
        let pole = |arg: Expr| (arg - 1).pow_i64(-1).unwrap();
        for difference in [
            exp(-&x) - exp(-2 * &x + 1),
            exp(-&x) - exp(2 * &x),
            exp(-&x) - exp(Expr::symbol("a") * &x),
            pole(x.clone()) - pole(2 * &x),
            sin(&x) - sin(2 * &x),
            exp(&x) - exp(2 * &x),
        ] {
            let source = difference.div(&x).unwrap();
            assert!(
                integrate_interval(&source, &var, Finite(&0.into()), PositiveInfinity).is_err(),
                "{source}"
            );
        }
    }
    #[test]
    fn positive_symbolic_rates_determine_the_logarithm() {
        use crate::math::{SymbolAssumptionKind, declarations::declared_symbol};
        let var = Symbol::new("x");
        let x = Expr::from(&var);
        let positive =
            |name| declared_symbol(name, [(SymbolAssumptionKind::Positive, true)]).unwrap();
        let a = positive("a");
        let b = positive("b");
        let source = (exp(-&a * &x) - exp(-&b * &x)).div(&x).unwrap();
        let value = integrate_interval(&source, &var, Finite(&0.into()), PositiveInfinity).unwrap();
        assert_eq!(
            value.without_conditions(),
            ln(b.div(&a).unwrap()).without_conditions()
        );
        assert!(!value.contains_symbol(&var));
    }

    #[test]
    fn nonzero_limit_at_infinity_reverses_the_sign() {
        let var = Symbol::new("x");
        let x = Expr::from(&var);
        let profile = |t: Expr| t.div(&(&t + 1)).unwrap();
        let source = (profile(2 * &x) - profile(5 * &x)).div(&x).unwrap();
        let value = integrate_interval(&source, &var, Finite(&0.into()), PositiveInfinity).unwrap();
        assert_eq!(value, -ln(Expr::rational(5, 2).unwrap()));
    }
}
