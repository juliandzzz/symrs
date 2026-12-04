#![allow(clippy::mutable_key_type)] // Expr caches a derived hash without affecting equality.

use std::collections::HashMap;
use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};

use crate::math::REAL_POWER_DOMAIN_PREDICATE;
use crate::{DomainCondition, Expr, ExprView, Symbol};

use super::data::LaurentData;
use super::evaluator::LaurentEvaluator;
use super::powers::{
    check_rational_power_magnitude, even_denominator, unit_rational_power, zero_base_power,
};
use super::{
    LaurentError, MAX_LAURENT_EXPRESSION_NODES, MAX_LAURENT_SERIES_ORDER, with_laurent_precision,
};

/// Expands a real expression with fractional powers at zero through `order`.
/// The retained powers are exact rationals. A bounded integer Laurent grid
/// resolves nested powers and analytic compositions without differentiating at
/// a branch point. The result retains the source domain and describes the
/// locally real branch(es) on a punctured neighborhood of zero.
pub fn puiseux_power_series(
    expression: &Expr,
    variable: &Symbol,
    order: usize,
) -> Result<Expr, LaurentError> {
    match single_power_series(expression, variable, order) {
        Ok(result) => return Ok(result),
        Err(
            LaurentError::ExpectedRationalPower
            | LaurentError::UnsupportedSymbol { .. }
            | LaurentError::UnsupportedFunction { .. }
            | LaurentError::UncertifiedDomainCondition { .. }
            | LaurentError::UnsupportedDomainPredicate { .. }
            | LaurentError::NonRationalPowerCoefficient,
        ) => {}
        Err(error) => return Err(error),
    }
    if expression.node_count() > MAX_LAURENT_EXPRESSION_NODES {
        return Err(LaurentError::ExpressionLimitExceeded {
            requested: expression.node_count(),
            maximum: MAX_LAURENT_EXPRESSION_NODES,
        });
    }
    let scale = ramification(
        expression,
        variable,
        &mut HashMap::new(),
        &mut LaurentEvaluator::new(variable, 0),
    )?;
    if scale <= 1 {
        return Err(LaurentError::ExpectedRationalPower);
    }
    let maximum = MAX_LAURENT_SERIES_ORDER / scale;
    if order > maximum {
        return Err(LaurentError::OrderLimitExceeded {
            requested: order,
            maximum,
        });
    }
    let expand_side = |left| {
        with_laurent_precision(expression, variable, order * scale, |evaluator| {
            let mut evaluator = evaluator.ramified(scale, left);
            let terms = expand_coefficients(&mut evaluator, expression, variable, order * scale)?;
            Ok((terms, evaluator.function_domain_conditions))
        })
    };
    let x = Expr::symbol(variable.name());
    let (result, extra) = match (expand_side(false), expand_side(true)) {
        (Ok((right, mut right_guards)), Ok((left, left_guards))) => {
            right_guards.extend(left_guards);
            (combine_sides(right, left, &x, scale), right_guards)
        }
        (Ok((terms, guards)), Err(LaurentError::NoRealPowerBranch)) => {
            (render_side(terms, &x, scale), guards)
        }
        (Err(LaurentError::NoRealPowerBranch), Ok((terms, guards))) => {
            (render_side(terms, &(-&x), scale), guards)
        }
        (Err(LaurentError::NoRealPowerBranch), Err(error)) | (Err(error), _) | (_, Err(error)) => {
            return Err(error);
        }
    };
    Ok(result.with_conditions(expression.domain_conditions().iter().cloned().chain(extra)))
}

fn ramification(
    expression: &Expr,
    variable: &Symbol,
    memo: &mut HashMap<Expr, usize>,
    regular: &mut LaurentEvaluator<'_>,
) -> Result<usize, LaurentError> {
    let limit = MAX_LAURENT_SERIES_ORDER;
    if let Some(&known) = memo.get(expression) {
        return Ok(known);
    }
    // Zero denotes a coefficient independent of the expansion variable.
    let mut scale = usize::from(expression.as_symbol() == Some(variable));
    for child in expression.children() {
        let other = ramification(child, variable, memo, regular)?;
        if other > 0 {
            scale = if scale == 0 {
                other
            } else {
                scale * (other / gcd(scale, other))
            };
            if scale > limit {
                return Err(LaurentError::RamificationLimitExceeded { maximum: limit });
            }
        }
    }
    if scale != 0 {
        let fractional = match expression.view() {
            ExprView::RationalPow { base, exponent } => Some((base, exponent.denom().to_usize())),
            ExprView::Function {
                function,
                args: [base],
            } if matches!(function.name(), "sqrt" | "Sqrt") => Some((base, Some(2))),
            ExprView::Function {
                function,
                args: [base, exponent],
            } if function.name() == "real_power" => exponent
                .as_rational()
                .map(|value| (base, value.denom().to_usize())),
            _ => None,
        };
        let denominator = fractional.map_or(Some(1), |(base, denominator)| {
            if regular
                .evaluate(base)
                .is_ok_and(|data| data.valuation().is_some_and(|(v, _)| v == 0))
            {
                Some(1)
            } else {
                denominator
            }
        });
        scale = denominator
            .and_then(|d| d.checked_mul(scale))
            .filter(|&degree| degree <= limit)
            .ok_or(LaurentError::RamificationLimitExceeded { maximum: limit })?;
    }
    memo.insert(expression.clone(), scale);
    Ok(scale)
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn expand_coefficients(
    evaluator: &mut LaurentEvaluator<'_>,
    expression: &Expr,
    variable: &Symbol,
    order: usize,
) -> Result<BTreeMap<i32, Expr>, LaurentError> {
    let symbol_error = match evaluator.evaluate(expression) {
        Ok(data) => {
            return Ok(data
                .retained(order)?
                .into_iter()
                .map(|(k, c)| (k, Expr::from_normalized_rational(c)))
                .collect());
        }
        Err(error @ LaurentError::UnsupportedSymbol { .. }) => error,
        Err(error) => return Err(error),
    };
    if !expression.without_conditions().contains_symbol(variable) {
        return Ok(BTreeMap::from([(0, expression.clone())]));
    }
    match expression.view() {
        ExprView::Add(terms) => {
            let mut result = BTreeMap::new();
            for term in terms {
                for (degree, coefficient) in expand_coefficients(evaluator, term, variable, order)?
                {
                    let sum = result.entry(degree).or_insert_with(|| Expr::integer(0));
                    *sum = &*sum + coefficient;
                }
            }
            Ok(result)
        }
        ExprView::Mul(factors) => {
            let (dependent, constants): (Vec<_>, Vec<_>) = factors
                .iter()
                .cloned()
                .partition(|factor| factor.without_conditions().contains_symbol(variable));
            if constants.is_empty() {
                return Err(symbol_error);
            }
            let coefficient = Expr::mul(constants);
            let terms = expand_coefficients(evaluator, &Expr::mul(dependent), variable, order)?;
            Ok(terms
                .into_iter()
                .map(|(degree, term)| (degree, &coefficient * term))
                .collect())
        }
        _ => Err(symbol_error),
    }
}

fn render_side(terms: BTreeMap<i32, Expr>, x: &Expr, scale: usize) -> Expr {
    Expr::add(terms.into_iter().map(|(degree, coefficient)| {
        monomial(
            coefficient,
            x,
            BigRational::new(degree.into(), scale.into()),
        )
    }))
}

fn combine_sides(
    mut right: BTreeMap<i32, Expr>,
    mut left: BTreeMap<i32, Expr>,
    x: &Expr,
    scale: usize,
) -> Expr {
    let square = Expr::pow(x.clone(), 2).expect("square of symbol");
    let half = Expr::rational(1, 2).expect("one half");
    let indices: BTreeSet<_> = right.keys().chain(left.keys()).copied().collect();
    let mut terms = Vec::new();
    for degree in indices {
        let r = right.remove(&degree).unwrap_or_else(|| Expr::integer(0));
        let l = left.remove(&degree).unwrap_or_else(|| Expr::integer(0));
        let exponent = BigRational::new(degree.into(), scale.into());
        let odd_numerator = exponent.numer().bit(0);
        if !even_denominator(&exponent) && if odd_numerator { l == -&r } else { l == r } {
            terms.push(monomial(r, x, exponent));
        } else {
            // On either side, the two basis functions are |x|^e and sgn(x)|x|^e.
            let even = &half * (&r + &l);
            let odd = &half * (r - l);
            terms.push(monomial(even, &square, &exponent / BigInt::from(2)));
            terms.push(monomial(
                x * odd,
                &square,
                (exponent - BigInt::from(1)) / BigInt::from(2),
            ));
        }
    }
    Expr::add(terms)
}

fn monomial(coefficient: Expr, x: &Expr, exponent: BigRational) -> Expr {
    if exponent.is_zero() || coefficient.as_rational().is_some_and(Zero::is_zero) {
        return coefficient;
    }
    coefficient * Expr::pow_rational(x.clone(), exponent).expect("symbolic coordinate")
}

fn single_power_series(
    expression: &Expr,
    variable: &Symbol,
    order: usize,
) -> Result<Expr, LaurentError> {
    let (base, exponent, domain) = match expression.view() {
        ExprView::RationalPow { base, exponent } => (base, exponent, None),
        ExprView::Function {
            function,
            args: [base, exponent],
        } if function.name() == "real_power"
            && let Some(value) = exponent.as_rational()
            && !value.is_integer() =>
        {
            let positive_base = DomainCondition::predicate(
                REAL_POWER_DOMAIN_PREDICATE,
                [base.clone(), exponent.clone()],
            );
            (base, value, Some(positive_base))
        }
        _ => return Err(LaurentError::ExpectedRationalPower),
    };
    check_rational_power_magnitude(exponent)?;
    with_laurent_precision(expression, variable, order, |mut evaluator| {
        let data = evaluator.evaluate(base)?;
        let mut pending = base.domain_conditions().to_vec();
        evaluator.verify_domain_conditions(&mut pending)?;
        let result = puiseux_power(&data, exponent, domain.is_some(), variable, order)?;
        Ok(result.with_conditions(
            expression
                .domain_conditions()
                .iter()
                .cloned()
                .chain(evaluator.function_domain_conditions)
                .chain(domain.clone()),
        ))
    })
}

fn puiseux_power(
    base: &LaurentData,
    exponent: &BigRational,
    positive_base_only: bool,
    variable: &Symbol,
    order: usize,
) -> Result<Expr, LaurentError> {
    let Some((valuation, leading)) = base.valuation() else {
        if base.exact() && positive_base_only {
            return Err(LaurentError::NoRealPowerBranch);
        }
        return zero_base_power(base, exponent).map(|()| Expr::integer(0));
    };
    let shift = exponent * BigInt::from(valuation);
    if positive_base_only && leading.is_negative() && valuation % 2 == 0 {
        return Err(LaurentError::NoRealPowerBranch);
    }
    let x = Expr::symbol(variable.name());
    let monomial = power_monomial(&x, valuation, &leading, &shift, exponent)?;
    let remaining = BigRational::from_integer(BigInt::from(order)) - &shift;
    if remaining.is_negative() {
        return Ok(Expr::integer(0));
    }
    let order = remaining
        .to_integer()
        .to_usize()
        .expect("bounded relative order");
    let unit = unit_rational_power(base, valuation, &leading, exponent, order)?;
    let unit = Expr::add(unit.into_iter().enumerate().filter_map(|(degree, c)| {
        if c.is_zero() {
            None
        } else if degree == 0 {
            Some(Expr::from_normalized_rational(c))
        } else {
            let power = Expr::pow(x.clone(), BigInt::from(degree)).expect("positive power");
            Some(Expr::mul([Expr::from_normalized_rational(c), power]))
        }
    }));
    Ok(Expr::mul([monomial, unit]))
}

fn power_monomial(
    x: &Expr,
    valuation: i64,
    leading: &BigRational,
    shift: &BigRational,
    exponent: &BigRational,
) -> Result<Expr, LaurentError> {
    let even = even_denominator(exponent);
    if even && leading.is_negative() && valuation % 2 == 0 {
        return Err(LaurentError::NoRealPowerBranch);
    }
    let (coordinate, degree) = if even && valuation != 0 && valuation % 2 == 0 {
        // A reduced exponent alone can lose the absolute value (e.g. sqrt(x²)).
        let square = Expr::pow(x.clone(), 2).expect("positive power");
        (square, shift / BigInt::from(2))
    } else if even && leading.is_negative() {
        (Expr::mul([Expr::integer(-1), x.clone()]), shift.clone())
    } else {
        (x.clone(), shift.clone())
    };
    let constant = if even { leading.abs() } else { leading.clone() };
    let constant = Expr::pow_rational(Expr::from_normalized_rational(constant), exponent.clone())
        .expect("nonzero constant on its real branch");
    if degree.is_zero() {
        Ok(constant)
    } else {
        let coordinate = Expr::pow_rational(coordinate, degree).expect("symbolic coordinate");
        Ok(Expr::mul([constant, coordinate]))
    }
}
