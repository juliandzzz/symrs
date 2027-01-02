//! Quotient normalization and exact leading-term extraction for local limits.

use std::collections::{BTreeSet, HashMap};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};

use crate::math::{MAX_TAYLOR_SERIES_POWER_EXPONENT, SeriesError, taylor_series};
use crate::{DomainCondition, Expr, ExprView, Symbol};

use super::LimitLimits;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ComputationError {
    Unsupported,
    ResourceLimit,
}

#[derive(Clone, Debug)]
pub(super) enum LeadingTerm {
    Found {
        order: usize,
        coefficient: BigRational,
        expanded_through: usize,
    },
    ExactZero,
    Unknown,
}

#[derive(Clone, Debug)]
pub(super) struct QuotientAnalysis {
    pub(super) numerator: LeadingTerm,
    pub(super) denominator: LeadingTerm,
    pub(super) function_conditions: BTreeSet<DomainCondition>,
}

pub(super) fn analyze_quotient(
    expression: &Expr,
    variable: &Symbol,
    limits: LimitLimits,
) -> Result<QuotientAnalysis, ComputationError> {
    let quotient = quotient_form(expression, limits)?;
    let (numerator, numerator_conditions) = leading_term(&quotient.numerator, variable, limits)?;
    let (denominator, denominator_conditions) =
        leading_term(&quotient.denominator, variable, limits)?;
    let function_conditions = numerator_conditions
        .into_iter()
        .chain(denominator_conditions)
        .collect();
    Ok(QuotientAnalysis {
        numerator,
        denominator,
        function_conditions,
    })
}

pub(super) fn leading_term(
    expression: &Expr,
    variable: &Symbol,
    limits: LimitLimits,
) -> Result<(LeadingTerm, BTreeSet<DomainCondition>), ComputationError> {
    let expression = expand_real_powers(expression, variable, limits)?;
    if expression.node_count() > limits.max_expression_nodes {
        return Err(ComputationError::ResourceLimit);
    }
    if expression
        .as_rational()
        .is_some_and(|value| value.is_zero())
    {
        return Ok((LeadingTerm::ExactZero, BTreeSet::new()));
    }
    // The local variable itself is an exact monomial. Avoid building a dense
    // Taylor vector of zeros when only its valuation is needed.
    if let ExprView::Pow { base, exponent } = expression.view()
        && base.as_symbol() == Some(variable)
        && let Some(order) = exponent.to_usize()
    {
        let term = if order > limits.max_taylor_order {
            LeadingTerm::Unknown
        } else {
            LeadingTerm::Found {
                order,
                coefficient: BigRational::one(),
                expanded_through: order,
            }
        };
        return Ok((
            term,
            expression.domain_conditions().iter().cloned().collect(),
        ));
    }

    let mut conditions = BTreeSet::new();
    let mut order = 0;
    loop {
        crate::check_cancelled().map_err(|_| ComputationError::ResourceLimit)?;
        let series = taylor_series(&expression, variable, order).map_err(map_series_error)?;
        conditions.extend(series.domain_conditions().iter().cloned());
        if let Some((degree, coefficient)) = series
            .coefficients()
            .iter()
            .enumerate()
            .find(|(_, coefficient)| !coefficient.is_zero())
        {
            return Ok((
                LeadingTerm::Found {
                    order: degree,
                    coefficient: coefficient.clone(),
                    expanded_through: series.order(),
                },
                conditions,
            ));
        }
        if order == limits.max_taylor_order {
            return Ok((LeadingTerm::Unknown, conditions));
        }
        order = if order == 0 {
            1.min(limits.max_taylor_order)
        } else {
            order.saturating_mul(2).min(limits.max_taylor_order)
        };
    }
}

fn expand_real_powers(
    expression: &Expr,
    variable: &Symbol,
    limits: LimitLimits,
) -> Result<Expr, ComputationError> {
    fn visit(
        expression: &Expr,
        variable: &Symbol,
        limits: LimitLimits,
        memo: &mut HashMap<Expr, Expr>,
    ) -> Result<Expr, ComputationError> {
        crate::check_cancelled().map_err(|_| ComputationError::ResourceLimit)?;
        if let Some(result) = memo.get(expression) {
            return Ok(result.clone());
        }
        let mut result = match expression.view() {
            ExprView::Rational(_) | ExprView::Symbol(_) => expression.clone(),
            ExprView::Add(terms) => Expr::add(
                terms
                    .iter()
                    .map(|term| visit(term, variable, limits, memo))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            ExprView::Mul(factors) => Expr::mul(
                factors
                    .iter()
                    .map(|factor| visit(factor, variable, limits, memo))
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            ExprView::Pow { base, exponent } => {
                Expr::pow(visit(base, variable, limits, memo)?, exponent.clone())
                    .map_err(|_| ComputationError::Unsupported)?
            }
            ExprView::RationalPow { base, exponent } => {
                Expr::pow_rational(visit(base, variable, limits, memo)?, exponent.clone())
                    .map_err(|_| ComputationError::Unsupported)?
            }
            ExprView::Function { function, args } => {
                let args = args
                    .iter()
                    .map(|argument| visit(argument, variable, limits, memo))
                    .collect::<Result<Vec<_>, _>>()?;
                if function.name() == "real_power" && args.len() == 2 {
                    let base = args[0].clone();
                    let exponent = args[1].clone();
                    if let Some(power) = exponent
                        .as_rational()
                        .filter(|power| power.denom().is_one())
                    {
                        Expr::pow(base, power.numer().clone())
                            .map_err(|_| ComputationError::Unsupported)?
                    } else {
                        let base_is_one = match taylor_series(&base, variable, 0) {
                            Ok(series) => series.coefficient(0).is_some_and(One::is_one),
                            Err(error) => match map_series_error(error) {
                                ComputationError::ResourceLimit => {
                                    return Err(ComputationError::ResourceLimit);
                                }
                                ComputationError::Unsupported => false,
                            },
                        };
                        if base_is_one {
                            let log_base = Expr::apply("log", [base]);
                            Expr::apply("exp", [Expr::mul([exponent, log_base])])
                        } else {
                            Expr::apply(function.name(), args)
                        }
                    }
                } else {
                    Expr::apply(function.name(), args)
                }
            }
        };
        for condition in expression.domain_conditions() {
            result = result.with_domain_condition(condition.clone());
        }
        if result.node_count() > limits.max_expression_nodes {
            return Err(ComputationError::ResourceLimit);
        }
        memo.insert(expression.clone(), result.clone());
        Ok(result)
    }

    visit(expression, variable, limits, &mut HashMap::new())
}

fn map_series_error(error: SeriesError) -> ComputationError {
    match error {
        SeriesError::Cancelled(_)
        | SeriesError::AllocationFailed { .. }
        | SeriesError::OrderLimitExceeded { .. }
        | SeriesError::PowerLimitExceeded { .. } => ComputationError::ResourceLimit,
        SeriesError::UnsupportedSymbol { .. }
        | SeriesError::UnsupportedFunction { .. }
        | SeriesError::UnsupportedFunctionArity { .. }
        | SeriesError::UnsupportedConstantTerm { .. }
        | SeriesError::NonInvertibleConstantTerm { .. } => ComputationError::Unsupported,
    }
}

#[derive(Clone, Debug)]
pub(super) struct QuotientForm {
    pub(super) numerator: Expr,
    pub(super) denominator: Expr,
}

pub(super) fn quotient_form(
    expression: &Expr,
    limits: LimitLimits,
) -> Result<QuotientForm, ComputationError> {
    crate::check_cancelled().map_err(|_| ComputationError::ResourceLimit)?;
    let form = match expression.view() {
        ExprView::Rational(_)
        | ExprView::Symbol(_)
        | ExprView::Function { .. }
        | ExprView::RationalPow { .. } => QuotientForm {
            numerator: expression.clone(),
            denominator: Expr::integer(1),
        },
        ExprView::Add(terms) => {
            let mut numerator = Expr::integer(0);
            let mut denominator = Expr::integer(1);
            for term in terms {
                let term = quotient_form(term, limits)?;
                numerator = Expr::add([
                    Expr::mul([numerator, term.denominator.clone()]),
                    Expr::mul([term.numerator, denominator.clone()]),
                ]);
                denominator *= term.denominator;
                check_quotient_size(&numerator, &denominator, limits)?;
            }
            QuotientForm {
                numerator,
                denominator,
            }
        }
        ExprView::Mul(factors) => {
            let mut numerators = Vec::with_capacity(factors.len());
            let mut denominators = Vec::with_capacity(factors.len());
            for factor in factors {
                let factor = quotient_form(factor, limits)?;
                numerators.push(factor.numerator);
                denominators.push(factor.denominator);
            }
            QuotientForm {
                numerator: Expr::mul(numerators),
                denominator: Expr::mul(denominators),
            }
        }
        ExprView::Pow { base, exponent } => {
            if exponent.is_zero() {
                QuotientForm {
                    numerator: Expr::integer(1),
                    denominator: Expr::integer(1),
                }
            } else {
                let negative = exponent.is_negative();
                let magnitude = exponent
                    .abs()
                    .to_u32()
                    .ok_or(ComputationError::ResourceLimit)?;
                if magnitude > MAX_TAYLOR_SERIES_POWER_EXPONENT {
                    return Err(ComputationError::ResourceLimit);
                }
                let base = quotient_form(base, limits)?;
                let magnitude = BigInt::from(magnitude);
                let powered_numerator = Expr::pow(base.numerator, magnitude.clone())
                    .map_err(|_| ComputationError::Unsupported)?;
                let powered_denominator = Expr::pow(base.denominator, magnitude)
                    .map_err(|_| ComputationError::Unsupported)?;
                if negative {
                    QuotientForm {
                        numerator: powered_denominator,
                        denominator: powered_numerator,
                    }
                } else {
                    QuotientForm {
                        numerator: powered_numerator,
                        denominator: powered_denominator,
                    }
                }
            }
        }
    };
    check_quotient_size(&form.numerator, &form.denominator, limits)?;
    Ok(form)
}

fn check_quotient_size(
    numerator: &Expr,
    denominator: &Expr,
    limits: LimitLimits,
) -> Result<(), ComputationError> {
    if numerator
        .node_count()
        .saturating_add(denominator.node_count())
        > limits.max_expression_nodes
    {
        Err(ComputationError::ResourceLimit)
    } else {
        Ok(())
    }
}
