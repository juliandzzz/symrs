//! Ordered parameter decisions for exponential and power growth.

use super::super::transseries::coefficient::parameter_facts;
use crate::math::{Piecewise, PiecewiseError, REAL_POWER_DOMAIN_PREDICATE, real_power};
use crate::{Assumptions, DomainCondition, Expr, ExprView, Predicate, Symbol};

use super::{
    GeneralLimitOutcome, LimitDirection, LimitError, LimitLimits, LimitTarget,
    limit_at_with_assumptions,
};

/// A parameter split or the ordinary evaluator’s result if no split is needed or justified.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PiecewiseLimitOutcome {
    /// An exact first-match decision over real parameters. `Infinity` denotes
    /// positive infinity; an uncovered path has no real approach on the requested side.
    Conditional(Piecewise),
    /// The original certificate or inconclusive outcome, without any extra assumptions.
    Ordinary(Box<GeneralLimitOutcome>),
}

/// As [`super::limit_at`], retaining unresolved signs in an ordered [`Piecewise`].
/// Supports `(x+c)^a exp(k x)` at positive infinity and finite points, with
/// the power taken on its positive-real domain. Either factor may be absent.
pub fn piecewise_limit_at(
    expression: &Expr,
    variable: &Symbol,
    target: LimitTarget,
    limits: LimitLimits,
) -> Result<PiecewiseLimitOutcome, LimitError> {
    piecewise_limit_at_with_assumptions(expression, variable, target, limits, &Assumptions::new())
}

/// Computes a conditional limit and discharges guards decided by the parameter facts.
pub fn piecewise_limit_at_with_assumptions(
    expression: &Expr,
    variable: &Symbol,
    target: LimitTarget,
    limits: LimitLimits,
    assumptions: &Assumptions,
) -> Result<PiecewiseLimitOutcome, LimitError> {
    let ordinary =
        limit_at_with_assumptions(expression, variable, target.clone(), limits, assumptions)?;
    if !matches!(
        ordinary,
        GeneralLimitOutcome::Unknown | GeneralLimitOutcome::Unsupported
    ) {
        return Ok(PiecewiseLimitOutcome::Ordinary(Box::new(ordinary)));
    }
    let Some(growth) = Growth::parse(expression, variable) else {
        return Ok(PiecewiseLimitOutcome::Ordinary(Box::new(ordinary)));
    };
    crate::check_cancelled()?;
    let cases = match target {
        LimitTarget::PositiveInfinity => growth.at_infinity(),
        LimitTarget::AtRational { point, direction } => {
            growth.at_point(Expr::from_normalized_rational(point), direction)
        }
        LimitTarget::AtExpression { point, direction } if fixed_real(&point, variable) => {
            growth.at_point(point, direction)
        }
        _ => return Ok(PiecewiseLimitOutcome::Ordinary(Box::new(ordinary))),
    };
    let cases = match cases {
        Ok(piecewise) => piecewise.refine(&parameter_facts(variable, assumptions)),
        Err(PiecewiseError::Cancelled(reason)) => return Err(reason.into()),
        Err(PiecewiseError::Allocation(_)) => {
            return Ok(PiecewiseLimitOutcome::Ordinary(Box::new(
                GeneralLimitOutcome::ResourceLimit,
            )));
        }
    };
    crate::check_cancelled()?;
    Ok(PiecewiseLimitOutcome::Conditional(cases))
}

struct Growth {
    shift: Option<Expr>,
    exponent: Expr,
    rate: Expr,
    guards: Vec<DomainCondition>,
}

impl Growth {
    fn parse(expression: &Expr, variable: &Symbol) -> Option<Self> {
        let mut power = None;
        let mut rate = None;
        for factor in factors(expression) {
            match factor.view() {
                ExprView::Function {
                    function,
                    args: [base, exponent],
                } if function.name() == "real_power"
                    && power.is_none()
                    && fixed_real(exponent, variable) =>
                {
                    power = Some((base, exponent));
                }
                ExprView::Function {
                    function,
                    args: [phase],
                } if function.name() == "exp" && rate.is_none() => {
                    let terms = factors(phase);
                    let index = terms.iter().position(|t| t.as_symbol() == Some(variable))?;
                    let k = Expr::mul(terms[..index].iter().chain(&terms[index + 1..]).cloned());
                    if !fixed_real(&k, variable) {
                        return None;
                    }
                    rate = Some(k);
                }
                _ => return None,
            }
        }
        let mut guards = Vec::new();
        for condition in expression.domain_conditions() {
            let args = match condition {
                DomainCondition::NonZero(arg) => std::slice::from_ref(arg),
                DomainCondition::Predicate { name, args } => {
                    if name.as_ref() == REAL_POWER_DOMAIN_PREDICATE
                        && let [base, exponent] = args.as_ref()
                        && power == Some((base, exponent))
                    {
                        continue;
                    }
                    args.as_ref()
                }
            };
            if args.iter().any(|arg| arg.contains_symbol(variable)) {
                return None;
            }
            guards.push(condition.clone());
        }
        let (shift, exponent) = match power {
            Some((base, exponent)) => {
                let shift = base - &Expr::from(variable);
                if !fixed_real(&shift, variable) {
                    return None;
                }
                (Some(shift), exponent.clone())
            }
            None => (None, Expr::integer(0)),
        };
        Some(Self {
            shift,
            exponent,
            rate: rate.unwrap_or_else(|| Expr::integer(0)),
            guards,
        })
    }

    fn at_infinity(self) -> Result<Piecewise, PiecewiseError> {
        // In log space the linear scale precedes log(x). A power sign is
        // consulted only on the path where both strict rate tests failed.
        let zero = Expr::integer(0).with_conditions(self.guards.clone());
        let infinity = Expr::symbol("Infinity").with_conditions(self.guards.clone());
        Piecewise::new(
            [
                (infinity.clone(), Predicate::positive(self.rate.clone())),
                (zero.clone(), Predicate::negative(self.rate)),
                (infinity, Predicate::positive(self.exponent.clone())),
                (zero, Predicate::negative(self.exponent)),
            ],
            Some(Expr::integer(1).with_conditions(self.guards)),
        )
    }

    fn at_point(
        mut self,
        point: Expr,
        direction: LimitDirection,
    ) -> Result<Piecewise, PiecewiseError> {
        self.guards.extend_from_slice(point.domain_conditions());
        let phase = self.rate * &point;
        let multiplier = if phase.is_zero() {
            Expr::integer(1)
        } else {
            Expr::apply("exp", [phase])
        };
        let Some(shift) = self.shift else {
            return Piecewise::new([], Some(multiplier.with_conditions(self.guards)));
        };
        let base = point + shift;
        let regular = real_power(base.clone(), self.exponent.clone()) * multiplier.clone();
        let mut branches = vec![(regular, Predicate::positive(base.clone()))];
        if direction == LimitDirection::Right {
            let at_zero = |opposite| {
                Predicate::Any(vec![
                    Predicate::not_equal(base.clone(), Expr::integer(0)),
                    opposite,
                ])
                .complement()
            };
            branches.extend([
                (
                    Expr::integer(0),
                    at_zero(Predicate::nonpositive(self.exponent.clone())),
                ),
                (
                    Expr::symbol("Infinity"),
                    at_zero(Predicate::nonnegative(self.exponent)),
                ),
                (multiplier, Predicate::equal(base, Expr::integer(0))),
            ]);
        }
        Piecewise::new(
            branches
                .into_iter()
                .map(|(value, condition)| (value.with_conditions(self.guards.clone()), condition)),
            None,
        )
    }
}

fn factors(expression: &Expr) -> &[Expr] {
    match expression.view() {
        ExprView::Mul(factors) => factors,
        _ => std::slice::from_ref(expression),
    }
}

fn fixed_real(expression: &Expr, variable: &Symbol) -> bool {
    expression.subexprs().all(|node| match node.view() {
        ExprView::Symbol(symbol) => symbol != variable,
        ExprView::Function { .. } | ExprView::RationalPow { .. } => false,
        _ => true,
    })
}
