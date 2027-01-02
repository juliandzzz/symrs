use std::cmp::Ordering;
use std::collections::BTreeSet;

use num_rational::BigRational;
use num_traits::{Signed, Zero};

use crate::math::{
    Assumptions, Predicate, PredicateDecision, RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE,
    REAL_NONNEGATIVE_DOMAIN_PREDICATE, REAL_POSITIVE_DOMAIN_PREDICATE,
    REAL_RATIONAL_POWER_DOMAIN_PREDICATE, RealAlgebraic, RealAlgebraicError,
    real_roots_with_limits,
};
use crate::{DomainCondition, Expr, Polynomial, RationalFunction, Symbol};

use super::evaluation::evaluate_rational_at;
use super::work::{
    Calculation, ComputationFailure, WorkMeter, check_rational_function, estimate_rational_degree,
};
use super::{
    DefiniteIntegralBound, DefiniteIntegralDivergence, DefiniteIntegralEndpoint,
    DefiniteIntegralLimits, DefiniteIntegralResourceLimit, DefiniteIntegralUnsupported,
};

pub(super) fn denominator_divergence(
    function: &RationalFunction,
    lower: &BigRational,
    upper: &BigRational,
    limits: DefiniteIntegralLimits,
    meter: &mut WorkMeter,
) -> Calculation<Option<DefiniteIntegralDivergence>> {
    let roots = locate_roots(function.denominator(), lower, upper, limits, meter)?;
    Ok(divergence_from_roots(roots))
}

#[derive(Clone, Copy, Default)]
pub(super) struct RootFlags {
    lower: bool,
    upper: bool,
    interior: bool,
    everywhere: bool,
}

pub(super) fn divergence_from_roots(roots: RootFlags) -> Option<DefiniteIntegralDivergence> {
    if roots.interior || roots.everywhere {
        Some(DefiniteIntegralDivergence::InteriorPole)
    } else if roots.lower {
        Some(DefiniteIntegralDivergence::EndpointBlowup {
            endpoint: DefiniteIntegralEndpoint::Lower,
        })
    } else if roots.upper {
        Some(DefiniteIntegralDivergence::EndpointBlowup {
            endpoint: DefiniteIntegralEndpoint::Upper,
        })
    } else {
        None
    }
}

pub(super) fn locate_roots(
    polynomial: &Polynomial,
    lower: &BigRational,
    upper: &BigRational,
    limits: DefiniteIntegralLimits,
    meter: &mut WorkMeter,
) -> Calculation<RootFlags> {
    let endpoints = std::cell::OnceCell::<Calculation<(RealAlgebraic, RealAlgebraic)>>::new();
    locate_roots_by(polynomial, limits, meter, |root| {
        let (lower, upper) = endpoints
            .get_or_init(|| {
                Ok((
                    RealAlgebraic::from_rational_with_limits(lower.clone(), limits.real_algebraic)
                        .map_err(map_real_algebraic_error)?,
                    RealAlgebraic::from_rational_with_limits(upper.clone(), limits.real_algebraic)
                        .map_err(map_real_algebraic_error)?,
                ))
            })
            .as_ref()
            .map_err(Clone::clone)?;
        Ok((
            root.compare_with_limits(lower, limits.real_algebraic)
                .map_err(map_real_algebraic_error)?,
            root.compare_with_limits(upper, limits.real_algebraic)
                .map_err(map_real_algebraic_error)?,
        ))
    })
}

pub(super) fn locate_roots_by(
    polynomial: &Polynomial,
    limits: DefiniteIntegralLimits,
    meter: &mut WorkMeter,
    mut compare: impl FnMut(&RealAlgebraic) -> Calculation<(Ordering, Ordering)>,
) -> Calculation<RootFlags> {
    meter.step()?;
    if polynomial.is_zero() {
        return Ok(RootFlags {
            everywhere: true,
            ..RootFlags::default()
        });
    }
    if polynomial.variables().len() > 1 {
        return Err(ComputationFailure::Unsupported(
            DefiniteIntegralUnsupported::OtherVariables,
        ));
    }
    let roots = real_roots_with_limits(polynomial, limits.real_algebraic)
        .map_err(map_real_algebraic_error)?;
    let mut flags = RootFlags::default();
    for root in roots {
        meter.step()?;
        let (lower_order, upper_order) = compare(&root)?;
        flags.lower |= lower_order == Ordering::Equal;
        flags.upper |= upper_order == Ordering::Equal;
        flags.interior |= matches!(
            (lower_order, upper_order),
            (Ordering::Greater, Ordering::Less) | (Ordering::Less, Ordering::Greater)
        );
    }
    Ok(flags)
}

pub(super) fn check_conditions_on_interval(
    conditions: &[DomainCondition],
    variable: &Symbol,
    lower: &BigRational,
    upper: &BigRational,
    limits: DefiniteIntegralLimits,
    meter: &mut WorkMeter,
) -> Calculation<()> {
    for condition in conditions {
        meter.step()?;
        let valid = match condition {
            DomainCondition::NonZero(argument) => {
                rational_sign_is_constant(argument, variable, lower, upper, limits, meter)?
                    .is_some_and(|(at_lower, at_upper)| !at_lower.is_zero() && !at_upper.is_zero())
            }
            DomainCondition::Predicate { name, args }
                if name.as_ref() == REAL_POSITIVE_DOMAIN_PREDICATE && args.len() == 1 =>
            {
                rational_sign_is_constant(&args[0], variable, lower, upper, limits, meter)?
                    .is_some_and(|(at_lower, at_upper)| {
                        at_lower.is_positive() && at_upper.is_positive()
                    })
            }
            DomainCondition::Predicate { name, args }
                if name.as_ref() == "real"
                    && args.len() == 1
                    && args[0].as_symbol() == Some(variable) =>
            {
                true
            }
            _ => false,
        };
        if !valid {
            return Err(ComputationFailure::Unsupported(
                DefiniteIntegralUnsupported::UncertifiedDomain,
            ));
        }
    }
    Ok(())
}

fn rational_sign_is_constant(
    expression: &Expr,
    variable: &Symbol,
    lower: &BigRational,
    upper: &BigRational,
    limits: DefiniteIntegralLimits,
    meter: &mut WorkMeter,
) -> Calculation<Option<(BigRational, BigRational)>> {
    let function = match RationalFunction::from_expr_algebraic(expression) {
        Ok(function) => function,
        Err(_) => return Ok(None),
    };
    check_rational_function(&function, variable, limits)?;
    let denominator_roots = locate_roots(function.denominator(), lower, upper, limits, meter)?;
    let numerator_roots = locate_roots(function.numerator(), lower, upper, limits, meter)?;
    if divergence_from_roots(denominator_roots).is_some()
        || divergence_from_roots(numerator_roots).is_some()
    {
        return Ok(None);
    }
    let at_lower = evaluate_rational_at(&function, variable, lower, limits, meter)?;
    let at_upper = evaluate_rational_at(&function, variable, upper, limits, meter)?;
    Ok(Some((at_lower, at_upper)))
}

pub(super) fn canonicalize_conditions(conditions: &mut Vec<DomainCondition>) {
    let mut unique = BTreeSet::new();
    unique.extend(conditions.drain(..));
    conditions.extend(unique);
}

pub(super) fn map_real_algebraic_error(error: RealAlgebraicError) -> ComputationFailure {
    match error {
        RealAlgebraicError::Cancelled(error) => error.into(),
        RealAlgebraicError::ResourceLimit { .. } | RealAlgebraicError::Groebner(_) => {
            ComputationFailure::ResourceLimit(DefiniteIntegralResourceLimit::RealAlgebraic(error))
        }
        _ => ComputationFailure::Unsupported(DefiniteIntegralUnsupported::UncertifiedDomain),
    }
}

pub(super) struct Interval<'a> {
    pub(super) lower: DefiniteIntegralBound<'a>,
    pub(super) upper: DefiniteIntegralBound<'a>,
    pub(super) facts: &'a Assumptions,
    pub(super) limits: DefiniteIntegralLimits,
}

impl Interval<'_> {
    pub(super) fn check_order(&self) -> Result<(), DefiniteIntegralUnsupported> {
        use DefiniteIntegralBound::{Finite, NegativeInfinity, PositiveInfinity};
        let invalid = match (self.lower, self.upper) {
            (PositiveInfinity, _) | (_, NegativeInfinity) => true,
            (NegativeInfinity, _) | (_, PositiveInfinity) => false,
            (Finite(lower), Finite(upper)) => {
                self.facts.decide(&Predicate::positive(
                    upper.without_conditions() - lower.without_conditions(),
                )) == PredicateDecision::False
            }
        };
        if invalid {
            return Err(DefiniteIntegralUnsupported::InvalidInterval);
        }
        Ok(())
    }

    pub(super) fn nonnegative(&self) -> bool {
        self.satisfies_sign(Predicate::nonnegative, false, true)
    }

    pub(super) fn strictly_positive(&self) -> bool {
        self.satisfies_sign(Predicate::nonnegative, false, true)
            && [self.lower, self.upper]
                .into_iter()
                .any(|bound| match bound {
                    DefiniteIntegralBound::Finite(value) => {
                        self.facts
                            .decide(&Predicate::positive(value.without_conditions()))
                            == PredicateDecision::True
                    }
                    DefiniteIntegralBound::PositiveInfinity => true,
                    DefiniteIntegralBound::NegativeInfinity => false,
                })
    }

    pub(super) fn discharge_variable_signs(
        &self,
        conditions: Vec<DomainCondition>,
        variable: &Symbol,
    ) -> Calculation<Vec<DomainCondition>> {
        let mut pending = Vec::new();
        for condition in conditions {
            if let DomainCondition::Predicate { name, args } = &condition
                && let [value] = args.as_ref()
                && value.as_symbol() == Some(variable)
            {
                if name.as_ref() == "real" {
                    continue;
                }
                let (predicate, negative, positive): (fn(Expr) -> Predicate, bool, bool) =
                    match name.as_ref() {
                        REAL_POSITIVE_DOMAIN_PREDICATE | "real.positive" => {
                            (Predicate::positive, false, true)
                        }
                        REAL_NONNEGATIVE_DOMAIN_PREDICATE
                        | RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE => {
                            (Predicate::nonnegative, false, true)
                        }
                        "real.negative" => (Predicate::negative, true, false),
                        "real.nonpositive" => (Predicate::nonpositive, true, false),
                        _ => {
                            pending.push(condition);
                            continue;
                        }
                    };
                let valid = match name.as_ref() {
                    REAL_POSITIVE_DOMAIN_PREDICATE | "real.positive" => self.strictly_positive(),
                    _ => self.satisfies_sign(predicate, negative, positive),
                };
                if !valid {
                    return Err(DefiniteIntegralUnsupported::UncertifiedDomain.into());
                }
            } else {
                pending.push(condition);
            }
        }
        Ok(pending)
    }

    fn satisfies_sign(
        &self,
        predicate: fn(Expr) -> Predicate,
        negative: bool,
        positive: bool,
    ) -> bool {
        [self.lower, self.upper]
            .into_iter()
            .all(|bound| match bound {
                DefiniteIntegralBound::Finite(value) => {
                    self.facts.decide(&predicate(value.without_conditions()))
                        == PredicateDecision::True
                }
                DefiniteIntegralBound::NegativeInfinity => negative,
                DefiniteIntegralBound::PositiveInfinity => positive,
            })
    }

    pub(super) fn pole(
        &self,
        polynomial: &Polynomial,
        meter: &mut WorkMeter,
    ) -> Calculation<Option<DefiniteIntegralDivergence>> {
        let roots = locate_roots_by(polynomial, self.limits, meter, |root| {
            Ok((
                self.compare_root(root, self.lower)?,
                self.compare_root(root, self.upper)?,
            ))
        })?;
        Ok(divergence_from_roots(roots))
    }

    fn compare_root(
        &self,
        root: &RealAlgebraic,
        bound: DefiniteIntegralBound<'_>,
    ) -> Calculation<Ordering> {
        let value = match bound {
            DefiniteIntegralBound::NegativeInfinity => return Ok(Ordering::Greater),
            DefiniteIntegralBound::PositiveInfinity => return Ok(Ordering::Less),
            DefiniteIntegralBound::Finite(value) => value,
        };
        if let Some(value) = value.as_rational() {
            let endpoint =
                RealAlgebraic::from_rational_with_limits(value.clone(), self.limits.real_algebraic)
                    .map_err(map_real_algebraic_error)?;
            return root
                .compare_with_limits(&endpoint, self.limits.real_algebraic)
                .map_err(map_real_algebraic_error);
        }
        let value = value.without_conditions();
        if root.is_zero() {
            return compare_zero_to_bound(self.facts, &value);
        }
        let isolation = root.isolating_interval();
        let lower = Expr::from_normalized_rational(isolation.lower().clone());
        let upper = Expr::from_normalized_rational(isolation.upper().clone());
        if self.facts.decide(&Predicate::nonpositive(&value - lower)) == PredicateDecision::True {
            Ok(Ordering::Greater)
        } else if self.facts.decide(&Predicate::nonnegative(value - upper))
            == PredicateDecision::True
        {
            Ok(Ordering::Less)
        } else {
            Err(DefiniteIntegralUnsupported::UncertifiedDomain.into())
        }
    }

    pub(super) fn check_conditions(
        &self,
        conditions: &[DomainCondition],
        variable: &Symbol,
        meter: &mut WorkMeter,
    ) -> Calculation<()> {
        use crate::math::REAL_POWER_DOMAIN_PREDICATE;
        let is_variable = |expr: &Expr| expr.as_symbol() == Some(variable);
        for condition in conditions {
            meter.step()?;
            let valid = match condition {
                DomainCondition::NonZero(argument) => {
                    guard_is_nonzero(argument, variable, self, meter)?
                }
                DomainCondition::Predicate { name, args } => match (name.as_ref(), args.as_ref()) {
                    (REAL_POWER_DOMAIN_PREDICATE, [base, exponent])
                        if is_variable(base) && !exponent.contains_symbol(variable) =>
                    {
                        self.strictly_positive()
                            && estimate_rational_degree(exponent, self.limits, meter)?.is_some()
                    }
                    (REAL_RATIONAL_POWER_DOMAIN_PREDICATE, [base, exponent])
                        if is_variable(base)
                            && let Some(power) = exponent.as_rational() =>
                    {
                        (power.denom().bit(0) || self.nonnegative())
                            && (power.is_positive()
                                || guard_is_nonzero(base, variable, self, meter)?)
                    }
                    (REAL_POSITIVE_DOMAIN_PREDICATE, [base]) if is_variable(base) => {
                        self.strictly_positive()
                    }
                    _ => false,
                },
            };
            if !valid {
                return Err(DefiniteIntegralUnsupported::UncertifiedDomain.into());
            }
        }
        Ok(())
    }
}

fn compare_zero_to_bound(facts: &Assumptions, bound: &Expr) -> Calculation<Ordering> {
    for (predicate, order) in [
        (Predicate::positive(bound.clone()), Ordering::Less),
        (Predicate::negative(bound.clone()), Ordering::Greater),
        (
            Predicate::equal(bound.clone(), Expr::integer(0)),
            Ordering::Equal,
        ),
    ] {
        if facts.decide(&predicate) == PredicateDecision::True {
            return Ok(order);
        }
    }
    Err(DefiniteIntegralUnsupported::UncertifiedDomain.into())
}

fn guard_is_nonzero(
    expression: &Expr,
    variable: &Symbol,
    interval: &Interval<'_>,
    meter: &mut WorkMeter,
) -> Calculation<bool> {
    interval.check_conditions(expression.domain_conditions(), variable, meter)?;
    let function = rational_function(expression, variable, interval, meter)?;
    Ok(interval.pole(function.denominator(), meter)?.is_none()
        && interval.pole(function.numerator(), meter)?.is_none())
}

pub(super) fn rational_function(
    expression: &Expr,
    variable: &Symbol,
    interval: &Interval<'_>,
    meter: &mut WorkMeter,
) -> Calculation<RationalFunction> {
    if estimate_rational_degree(expression, interval.limits, meter)?.is_none() {
        return Err(DefiniteIntegralUnsupported::Integrand.into());
    }
    let function = RationalFunction::from_expr_algebraic(expression)
        .map_err(|_| DefiniteIntegralUnsupported::Integrand)?;
    check_rational_function(&function, variable, interval.limits)?;
    Ok(function)
}
