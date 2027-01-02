//! Exact real-root isolation and real polynomial-system solving.

use crate::math::solving::real_rur::{RurOptions, solve_rur_with};
use crate::math::{GroebnerLimits, RealAlgebraicLimits, RealPolynomialSolutionSet};
use crate::{Expr, ExprView, Polynomial, RealAlgebraic, Symbol};
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::ToPrimitive;

use super::{SolveError, SolveResult};
use crate::math::declarations::strip_symbol_declarations_for;
use crate::math::evaluate_real_algebraic_expression;
use crate::math::solving::zero_dimensional_solver::matches_embedding;
use crate::math::{PolynomialUtilityOutcome, coefficient_in_variable, polynomial_in_variable};
use symrs_algebra::ideal::RealCoefficients;

/// Exact strategy for a finite system over the reals.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RealSystemMethod {
    /// Use RUR, reducing a nonradical ideal to its distinct points if necessary.
    Auto,
    /// Require a radical ideal for RUR reconstruction.
    Rur,
    /// Solve by triangular back-substitution.
    Triangular,
}

/// Solve for all distinct points, in declared coordinate order.
pub fn solve_real_system(
    polynomials: &[Polynomial],
    variables: &[Symbol],
    method: RealSystemMethod,
) -> SolveResult<Vec<Vec<RealAlgebraic>>> {
    crate::check_cancelled()?;
    let options = match method {
        RealSystemMethod::Auto => RurOptions::reduced(),
        RealSystemMethod::Rur => RurOptions::new(),
        RealSystemMethod::Triangular => {
            return RealPolynomialSolutionSet::solve(polynomials, variables)
                .map(|solution| solution.solutions().to_vec())
                .map_err(SolveError::invalid);
        }
    };
    solve_rur_with(polynomials, variables, options)
        .map(|solution| solution.solutions().to_vec())
        .map_err(SolveError::invalid)
}

/// Solve polynomial expressions over exact algebraic coefficients. The lifted
/// coefficient coordinate is not part of the returned tuples.
pub fn solve_real_system_exprs(
    expressions: &[Expr],
    variables: &[Symbol],
    method: RealSystemMethod,
) -> SolveResult<Vec<Vec<RealAlgebraic>>> {
    crate::check_cancelled()?;
    let field = RealCoefficients::discover(expressions, variables).map_err(SolveError::invalid)?;
    solve_over_coefficients(expressions, variables, method, &field)
}

pub(super) fn algebraic_real_system(
    expressions: &[Expr],
    variables: &[Symbol],
) -> SolveResult<Option<Vec<Vec<RealAlgebraic>>>> {
    let field = RealCoefficients::discover(expressions, variables).map_err(SolveError::invalid)?;
    if field.is_rational() {
        return Ok(None);
    }
    solve_over_coefficients(expressions, variables, RealSystemMethod::Auto, &field).map(Some)
}

fn solve_over_coefficients(
    expressions: &[Expr],
    variables: &[Symbol],
    method: RealSystemMethod,
    field: &RealCoefficients,
) -> SolveResult<Vec<Vec<RealAlgebraic>>> {
    let mut system_variables = variables.to_vec();
    let mut polynomials = Vec::with_capacity(expressions.len());
    for expression in expressions {
        crate::check_cancelled()?;
        if field.is_rational() {
            polynomials.push(polynomial_input(expression, variables)?);
            continue;
        }
        for guard in expression.domain_conditions() {
            match guard {
                crate::DomainCondition::NonZero(x)
                    if x.free_symbols_iter().next().is_none()
                        && !field.rational(x).map_err(SolveError::invalid)?.is_zero() => {}
                _ => return Err(SolveError::invalid("domain-restricted polynomial")),
            }
        }
        let value = field.rational(expression).map_err(SolveError::invalid)?;
        polynomials.push(value.to_polynomial().map_err(SolveError::invalid)?);
    }
    let embedding = field
        .adjoin(&mut system_variables, &mut polynomials)
        .map_err(SolveError::invalid)?
        .map(evaluate_real_algebraic_expression)
        .transpose()
        .map_err(SolveError::invalid)?;
    let rows = solve_real_system(&polynomials, &system_variables, method)?;
    let mut result = Vec::with_capacity(rows.len());
    for mut row in rows {
        crate::check_cancelled()?;
        if matches_embedding(&row, embedding.as_ref(), RealAlgebraicLimits::default())
            .map_err(SolveError::invalid)?
        {
            row.truncate(variables.len());
            result.push(row);
        }
    }
    Ok(result)
}

/// Express the roots of a univariate polynomial in radicals when possible.
pub fn roots_of_expression(
    expression: &Expr,
    variable: &Symbol,
    assumptions: Option<&crate::math::Assumptions>,
) -> SolveResult<Option<Vec<(Expr, usize)>>> {
    crate::check_cancelled()?;
    let expression = &strip_symbol_declarations_for(expression, variable);

    let degree = match polynomial_in_variable(expression, variable) {
        PolynomialUtilityOutcome::Value(Some(degree @ 1..=4)) => degree,
        PolynomialUtilityOutcome::Value(_) | PolynomialUtilityOutcome::Unsupported(_) => {
            return Ok(None);
        }
        PolynomialUtilityOutcome::NotPolynomial => {
            return Err(SolveError::invalid(format!(
                "expression is not a polynomial in {}",
                variable.name()
            )));
        }
    };
    Ok(
        coefficients_in(expression, variable, degree).and_then(|coefficients| match assumptions {
            Some(facts) => crate::math::radical_roots_with_assumptions(&coefficients, facts),
            None => crate::math::radical_roots(&coefficients),
        }),
    )
}

pub(super) fn coefficients_in(
    expression: &Expr,
    variable: &Symbol,
    degree: u32,
) -> Option<Vec<Expr>> {
    (0..=degree)
        .map(
            |power| match coefficient_in_variable(expression, variable, power) {
                PolynomialUtilityOutcome::Value(coefficient) => Some(coefficient),
                _ => None,
            },
        )
        .collect()
}

pub fn real_algebraic_to_f64(value: &RealAlgebraic) -> SolveResult<f64> {
    approximate(value, 17)?
        .to_f64()
        .filter(|value| value.is_finite())
        .ok_or_else(|| SolveError::limit("real root is outside the float range"))
}

/// Approximate a certified real root with two guard digits.
pub fn approximate(value: &RealAlgebraic, digits: u32) -> SolveResult<BigRational> {
    let precision = digits
        .checked_add(2)
        .ok_or_else(|| SolveError::limit("root precision overflow"))?;
    let tolerance = BigRational::new(1.into(), BigInt::from(10).pow(precision));
    value
        .approximate_relative(&tolerance, RealAlgebraicLimits::default())
        .map_err(SolveError::invalid)
}

/// Bound expansion work before constructing a rational polynomial.
pub fn polynomial_input(expression: &Expr, variables: &[Symbol]) -> SolveResult<Polynomial> {
    let budget = PolynomialInputBudget::new(variables);
    budget.bound(expression, 0, &mut 0)?;
    let polynomial = Polynomial::from_expr(expression).map_err(SolveError::invalid)?;
    check_polynomial_input(&polynomial, variables)?;
    Ok(polynomial)
}

pub fn check_polynomial_input(polynomial: &Polynomial, vars: &[Symbol]) -> SolveResult<()> {
    if let Some(var) = polynomial
        .variables()
        .iter()
        .find(|var| !vars.contains(var))
    {
        return Err(SolveError::invalid(format!(
            "polynomial uses undeclared variable {}",
            var.name()
        )));
    }
    if polynomial.term_count() > GroebnerLimits::default().max_terms_per_polynomial {
        return Err(SolveError::invalid(
            "polynomial input exceeds the term limit",
        ));
    }
    Ok(())
}

struct PolynomialInputBudget<'a> {
    variables: &'a [Symbol],
    algebraic_limits: RealAlgebraicLimits,
}

impl<'a> PolynomialInputBudget<'a> {
    fn new(variables: &'a [Symbol]) -> Self {
        Self {
            variables,
            algebraic_limits: RealAlgebraicLimits::default(),
        }
    }

    // Polynomial::from_expr expands products and powers before the solver sees them.
    // Bound the expression walk and estimate the expansion size first.
    fn bound(&self, expr: &Expr, depth: usize, visited: &mut usize) -> SolveResult<(usize, usize)> {
        crate::check_cancelled()?;
        *visited = visited.checked_add(1).ok_or_else(|| {
            SolveError::invalid("polynomial expression exceeds the input size limit")
        })?;
        let max_terms = self.algebraic_limits.groebner.max_terms_per_polynomial;
        if depth > 128 || *visited > max_terms {
            return Err(SolveError::invalid(
                "polynomial expression exceeds the input size limit",
            ));
        }
        let (degree, terms) = match expr.view() {
            ExprView::Rational(rational) => {
                if rational.numer().bits().max(rational.denom().bits())
                    > self.algebraic_limits.max_coefficient_bits
                {
                    return Err(SolveError::invalid(
                        "polynomial coefficient exceeds the bit limit",
                    ));
                }
                (0, 1)
            }
            ExprView::Symbol(var) => {
                if !self.variables.contains(var) {
                    return Err(SolveError::invalid(format!(
                        "polynomial uses undeclared variable {}",
                        var.name()
                    )));
                }
                (1, 1)
            }
            ExprView::Add(children) => {
                let mut degree = 0;
                let mut terms = 0usize;
                for child in children {
                    let (child_degree, child_terms) = self.bound(child, depth + 1, visited)?;
                    degree = degree.max(child_degree);
                    terms = terms.saturating_add(child_terms);
                }
                (degree, terms)
            }
            ExprView::Mul(children) => {
                let mut degree = 0usize;
                let mut terms = 1usize;
                for child in children {
                    let (child_degree, child_terms) = self.bound(child, depth + 1, visited)?;
                    degree = degree.saturating_add(child_degree);
                    terms = terms.saturating_mul(child_terms);
                }
                (degree, terms)
            }
            ExprView::Pow { base, exponent } => {
                let exponent = exponent.to_u32().ok_or_else(|| {
                    SolveError::invalid("polynomial powers must have a nonnegative u32 exponent")
                })?;
                let (degree, terms) = self.bound(base, depth + 1, visited)?;
                (
                    degree.saturating_mul(exponent as usize),
                    terms.saturating_pow(exponent),
                )
            }
            _ => {
                return Err(SolveError::invalid(
                    "expected a polynomial over the rationals",
                ));
            }
        };
        if degree > self.algebraic_limits.max_degree {
            return Err(SolveError::invalid(
                "polynomial input exceeds the degree limit",
            ));
        }
        let terms = if self.variables.len() <= 1 {
            terms.min(degree.saturating_add(1))
        } else {
            terms
        };
        if terms > max_terms {
            return Err(SolveError::invalid(
                "polynomial expansion exceeds the term limit",
            ));
        }
        Ok((degree, terms))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn algebraic_compositum_keeps_one_of_four_real_embeddings() {
        let [x, y] = ["x", "y"].map(Expr::symbol);
        let variables = ["x", "y"].map(Symbol::new);
        let equations = [
            x - Expr::apply("sqrt", [Expr::integer(2)]),
            y - Expr::apply("sqrt", [Expr::integer(3)]),
        ];
        let rows = solve_real_system_exprs(&equations, &variables, RealSystemMethod::Auto).unwrap();
        assert_eq!(rows.len(), 1);
        for (root, d) in rows[0].iter().zip([2, 3]) {
            assert!(
                root.compare_rational_with_limits(
                    &BigRational::from_integer(0.into()),
                    RealAlgebraicLimits::default()
                )
                .unwrap()
                .is_gt()
            );
            assert!(
                root.multiply(root)
                    .unwrap()
                    .equals(
                        &RealAlgebraic::from_rational(BigRational::from_integer(d.into())).unwrap()
                    )
                    .unwrap()
            );
        }
    }

    #[test]
    fn algebraic_real_system_respects_cube_roots_and_gaussian_equations() {
        let [x, y] = ["x", "y"].map(Expr::symbol);
        let variables = ["y", "x"].map(Symbol::new);
        let i = Expr::exact_constant(crate::ExactConstant::ImaginaryUnit);
        let a = Expr::pow_rational(Expr::integer(2), BigRational::new(1.into(), 3.into())).unwrap();
        let system = [x.clone() - a + i.clone() * (y.clone() - Expr::pow(x.clone(), 3).unwrap())];
        let rows = solve_real_system_exprs(&system, &variables, RealSystemMethod::Auto).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].len(), 2);
        assert_eq!(
            rows[0][0].exact_rational(),
            Some(BigRational::from_integer(2.into()))
        );
        assert!(
            rows[0][1]
                .pow_integer_with_limits(3, RealAlgebraicLimits::default())
                .unwrap()
                .equals(&rows[0][0])
                .unwrap()
        );
        assert!(
            solve_real_system_exprs(&[x - i, y], &variables, RealSystemMethod::Auto)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn only_strict_rur_rejects_repeated_roots() {
        let generators =
            [Polynomial::from_expr(&Expr::pow(Expr::symbol("x"), 2).unwrap()).unwrap()];
        let variables = [Symbol::new("x")];
        for method in [RealSystemMethod::Auto, RealSystemMethod::Triangular] {
            let rows = solve_real_system(&generators, &variables, method).unwrap();
            assert!(matches!(rows.as_slice(), [row] if row.len() == 1 && row[0].is_zero()));
        }
        assert!(solve_real_system(&generators, &variables, RealSystemMethod::Rur).is_err());
    }

    #[test]
    fn float_conversion_preserves_small_roots_and_propagates_interruption() {
        let x = Expr::symbol("x");
        let poly = Polynomial::from_expr(
            &(Expr::pow(Expr::integer(2), 200).unwrap() * Expr::pow(x, 2).unwrap()
                - Expr::integer(2)),
        )
        .unwrap();
        let roots = crate::real_roots(&poly).unwrap();
        let expected = 2.0_f64.sqrt() * 2.0_f64.powi(-100);
        assert!((real_algebraic_to_f64(&roots[1]).unwrap() / expected - 1.0).abs() <= f64::EPSILON);
        let token = crate::CancellationToken::new();
        token.cancel();
        assert!(crate::with_cancellation(&token, || real_algebraic_to_f64(&roots[1])).is_err());
    }
}
