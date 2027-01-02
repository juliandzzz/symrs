//! Exact alphabet discovery and contour-preserving alternative charts.

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_traits::Signed;
use symrs_algebra::{Polynomial, RationalFunction, RationalFunctionError};
use symrs_core::{Expr, ExprView, Symbol, free_symbols};

use crate::hyperlog::fibration::FibrationError;
use crate::hyperlog::fubini::{
    LinearOrder, LinearReducibilityOptions, find_linear_integration_order,
};
use crate::hyperlog::rational::RationalKernelError;
use crate::hyperlog::rationalize::{QuadraticRationalization, quadratic_discriminant};

use super::contract::IntegrationError;

pub(super) fn search_order(
    expression: &Expr,
    variables: &[Symbol],
    options: &LinearReducibilityOptions,
) -> Result<LinearOrder, IntegrationError> {
    let mut alphabet = Vec::new();
    collect_singularities(expression, variables, &mut alphabet)?;
    Ok(find_linear_integration_order(&alphabet, variables, options)?.order)
}

pub(super) fn retry(
    expression: &Expr,
    variables: &[Symbol],
    original: IntegrationError,
    evaluate: impl Fn(Expr, &[Symbol]) -> Result<Expr, IntegrationError>,
) -> Result<Expr, IntegrationError> {
    if !is_coordinate_obstruction(&original) {
        return Err(original);
    }
    let radicals = polynomial_radicals(expression)?;
    let mut radicands: BTreeMap<_, _> = radicals
        .values()
        .map(|(p, _)| (p.to_expr(), p.clone()))
        .collect();
    match &original {
        IntegrationError::ObstructedOrder(LinearOrder::Obstructed {
            remaining_variables,
            obstructing_polynomials,
            ..
        }) => {
            for polynomial in obstructing_polynomials {
                for variable in remaining_variables {
                    symrs_core::check_cancelled()?;
                    if let Some(discriminant) = quadratic_discriminant(polynomial, variable)? {
                        radicands.insert(discriminant.to_expr(), discriminant);
                    }
                }
                radicands.insert(polynomial.to_expr(), polynomial.clone());
            }
        }
        IntegrationError::Kernel(RationalKernelError::Nonlinear(p))
        | IntegrationError::Fibration(FibrationError::Kernel(RationalKernelError::Nonlinear(p))) => {
            let polynomial = RationalFunction::from_expr_algebraic(p)?
                .numerator()
                .clone();
            radicands.insert(polynomial.to_expr(), polynomial);
        }
        _ => {}
    }
    let parameter = fresh_parameter(expression, variables);
    let mut chart_variables = variables.to_vec();
    for (index, variable) in variables.iter().enumerate() {
        for radicand in radicands.values() {
            symrs_core::check_cancelled()?;
            let Some(chart) =
                QuadraticRationalization::positive_half_line(radicand, variable, &parameter)?
            else {
                continue;
            };
            let powers = radicals.iter().filter_map(|(node, (polynomial, power))| {
                (polynomial == radicand).then_some((node, power))
            });
            let transformed = chart.pullback_density(expression, powers)?;
            chart_variables[index] = parameter.clone();
            match evaluate(transformed, &chart_variables) {
                Err(error) if is_coordinate_obstruction(&error) => {}
                result => return result,
            }
        }
        chart_variables[index] = variable.clone();
    }
    Err(original)
}

fn collect_singularities(
    expression: &Expr,
    variables: &[Symbol],
    alphabet: &mut Vec<Polynomial>,
) -> Result<(), IntegrationError> {
    symrs_core::check_cancelled()?;
    let symbols = free_symbols(expression);
    let Some(variable) = variables.iter().find(|var| symbols.contains(*var)) else {
        return Ok(());
    };
    match RationalFunction::from_expr_algebraic(expression) {
        Ok(coefficient) => {
            alphabet.push(coefficient.denominator().clone());
            return Ok(());
        }
        Err(RationalFunctionError::UnsupportedExpression(_)) => (),
        Err(error) => return Err(error.into()),
    }
    match expression.view() {
        ExprView::Add(terms) | ExprView::Mul(terms) => {
            for term in terms {
                collect_singularities(term, variables, alphabet)?;
            }
        }
        ExprView::Pow { base, exponent } if exponent.is_positive() => {
            collect_singularities(base, variables, alphabet)?;
        }
        ExprView::Function { function, args } => match (function.name(), args) {
            ("Log", [argument]) => {
                let rational = RationalFunction::from_expr_algebraic(argument)?;
                append_divisor(&rational, alphabet);
            }
            ("G", [_, ..]) => {
                let mut points = args
                    .iter()
                    .map(RationalFunction::from_expr_algebraic)
                    .collect::<Result<Vec<_>, _>>()?;
                points.push(RationalFunction::zero());
                // Deletions in the total differential can make any two points adjacent.
                for (i, point) in points.iter().enumerate() {
                    for earlier in &points[..i] {
                        symrs_core::check_cancelled()?;
                        append_divisor(&point.sub(earlier)?, alphabet);
                    }
                }
            }
            _ => return Err(IntegrationError::unsupported(expression, variable)),
        },
        _ => return Err(IntegrationError::unsupported(expression, variable)),
    }
    Ok(())
}

fn append_divisor(rational: &RationalFunction, alphabet: &mut Vec<Polynomial>) {
    if !rational.is_zero() {
        alphabet.push(rational.numerator().clone());
        alphabet.push(rational.denominator().clone());
    }
}
fn is_coordinate_obstruction(error: &IntegrationError) -> bool {
    matches!(
        error,
        IntegrationError::ObstructedOrder(_)
            | IntegrationError::UnsupportedDependence { .. }
            | IntegrationError::Kernel(RationalKernelError::Nonlinear(_))
            | IntegrationError::Rational(RationalFunctionError::UnsupportedExpression(_))
            | IntegrationError::Fibration(
                FibrationError::Kernel(RationalKernelError::Nonlinear(_))
                    | FibrationError::Rational(RationalFunctionError::UnsupportedExpression(_))
            )
    )
}

fn polynomial_radicals(
    expression: &Expr,
) -> Result<BTreeMap<Expr, (Polynomial, BigInt)>, IntegrationError> {
    let mut radicals = BTreeSet::new();
    expression.visit_unique(|node| {
        if let ExprView::RationalPow { exponent, .. } = node.view()
            && *exponent.denom() == 2.into()
        {
            radicals.insert(node.clone());
        }
    });
    let mut polynomials = BTreeMap::new();
    for radical in radicals {
        let ExprView::RationalPow { base, exponent } = radical.view() else {
            unreachable!()
        };
        match RationalFunction::from_expr_algebraic(base) {
            Ok(value) if value.denominator() == &Polynomial::one() => {
                let power = exponent.numer().clone();
                polynomials.insert(radical, (value.numerator().clone(), power));
            }
            Ok(_) | Err(RationalFunctionError::UnsupportedExpression(_)) => {}
            Err(error) => return Err(error.into()),
        }
    }
    Ok(polynomials)
}

fn fresh_parameter(expression: &Expr, variables: &[Symbol]) -> Symbol {
    let mut used = free_symbols(expression);
    used.extend(variables.iter().cloned());
    (0..)
        .map(|index| Symbol::new(format!("hyperlog_chart_{index}")))
        .find(|candidate| !used.contains(candidate))
        .expect("a finite expression does not use all fresh names")
}
