//! Exact solution sets for univariate rational expressions.

use num_traits::{Signed, ToPrimitive};
use pyo3::exceptions::{PyNotImplementedError, PyOverflowError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyModule;
use symrs::{
    DomainCondition, Expr, ExprView, Polynomial, PolynomialConstraint, PolynomialRelation,
    RationalFunction, RationalInequalityError, RationalInequalityLimits,
    RationalInequalitySolution, Symbol, solve_rational_inequalities,
};

use super::roots::RealRoot;
use super::transcendental::PySymbolicSet;
use crate::core::PyExpr;
use crate::support::symrs_error;

type OpenInterval = (Option<RealRoot>, Option<RealRoot>);
type SolutionSet = (Vec<OpenInterval>, Vec<RealRoot>);

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(solve_rational_inequality, module)?)?;
    module.add_function(wrap_pyfunction!(_solve_rational_set, module)?)
}

/// Solve expr op 0 exactly over the reals for a univariate rational expression.
///
/// Returns (open_intervals, included_points), both in increasing order. Finite
/// bounds and included points are RealRoot objects; None denotes an unbounded
/// end. Included points are listed separately, even at interval endpoints.
/// The operators are >, >=, <, <=, ==, and !=. Poles and source holes are excluded.
#[pyfunction]
#[pyo3(signature = (expr, var, op = ">"))]
fn solve_rational_inequality(
    expr: &Bound<'_, PyAny>,
    var: &Bound<'_, PyAny>,
    op: &str,
) -> PyResult<SolutionSet> {
    let solution = solve_inequality(expr, var, op)?;
    let root = |value| RealRoot {
        value,
        multiplicity: None,
    };
    let intervals = solution
        .intervals
        .into_iter()
        .map(|interval| (interval.lower.map(root), interval.upper.map(root)))
        .collect();
    let points = solution.points.into_iter().map(root).collect();
    Ok((intervals, points))
}

#[pyfunction]
fn _solve_rational_set(
    expr: &Bound<'_, PyAny>,
    var: &Bound<'_, PyAny>,
    op: &str,
) -> PyResult<PySymbolicSet> {
    solve_inequality(expr, var, op).map(PySymbolicSet::from_rational_solution)
}

fn solve_inequality(
    expr: &Bound<'_, PyAny>,
    var: &Bound<'_, PyAny>,
    op: &str,
) -> PyResult<RationalInequalitySolution> {
    let relation = match op {
        ">" => PolynomialRelation::Greater,
        ">=" => PolynomialRelation::GreaterOrEqual,
        "<" => PolynomialRelation::Less,
        "<=" => PolynomialRelation::LessOrEqual,
        "==" => PolynomialRelation::Equal,
        "!=" => PolynomialRelation::NotEqual,
        _ => return Err(PyValueError::new_err("op must be >, >=, <, <=, ==, or !=")),
    };
    let py = expr.py();
    let expr = PyExpr::coerce_expr(expr)?;
    let var = PyExpr::coerce_symbol(var)?;
    py.detach(|| {
        let constraints = lower_constraints(&expr, &var, relation)?;
        solve_rational_inequalities(&constraints).map_err(|error| match error {
            RationalInequalityError::ResourceLimit(_) => {
                PyOverflowError::new_err(error.to_string())
            }
            _ => symrs_error(error),
        })
    })
}

fn lower_constraints(
    expression: &Expr,
    variable: &Symbol,
    relation: PolynomialRelation,
) -> PyResult<Vec<PolynomialConstraint>> {
    let limits = RationalInequalityLimits::default();
    // The value and every source guard each lower to two constraints.
    if expression.domain_conditions().len() >= limits.max_constraints / 2 {
        return Err(PyOverflowError::new_err(
            "too many rational inequality domain guards",
        ));
    }
    let mut budget = RationalInputBudget {
        variable,
        limits,
        nodes: 0,
    };
    let function = budget.convert(expression)?;
    let polynomial = match relation {
        PolynomialRelation::Equal | PolynomialRelation::NotEqual => function.numerator().clone(),
        // Multiplication by the square of a nonzero denominator preserves sign.
        _ => function
            .numerator()
            .mul(function.denominator())
            .map_err(symrs_error)?,
    };
    let mut constraints = vec![
        PolynomialConstraint {
            polynomial,
            relation,
        },
        nonzero(function.denominator()),
    ];

    // The reduced denominator does not describe holes canceled from the source.
    for condition in expression.domain_conditions() {
        let DomainCondition::NonZero(argument) = condition else {
            return Err(PyNotImplementedError::new_err(
                "rational inequalities support only nonzero source domain guards",
            ));
        };
        let guard = budget.convert(argument)?;
        constraints.extend([nonzero(guard.numerator()), nonzero(guard.denominator())]);
    }
    Ok(constraints)
}

fn nonzero(polynomial: &Polynomial) -> PolynomialConstraint {
    PolynomialConstraint {
        polynomial: polynomial.clone(),
        relation: PolynomialRelation::NotEqual,
    }
}

/// Preflight before expansion by the unbounded algebraic field conversion.
struct RationalInputBudget<'a> {
    variable: &'a Symbol,
    limits: RationalInequalityLimits,
    nodes: usize,
}

/// Upper bounds on degrees and the bits of integer coefficient 1-norms
/// before cancellation, with rational coefficients cleared into the denominator.
#[derive(Default)]
struct RationalSize {
    numerator: usize,
    denominator: usize,
    bits: u64,
}

impl RationalInputBudget<'_> {
    fn convert(&mut self, expr: &Expr) -> PyResult<RationalFunction> {
        self.bound(expr, 0)?;
        RationalFunction::from_expr_algebraic(expr).map_err(symrs_error)
    }

    fn bound(&mut self, expr: &Expr, depth: usize) -> PyResult<RationalSize> {
        self.nodes += 1;
        if depth > 128 || self.nodes > 4096 {
            return Err(PyOverflowError::new_err(
                "rational inequality expression exceeds the size limit",
            ));
        }
        let size = match expr.view() {
            ExprView::Rational(value) => RationalSize {
                bits: value.numer().bits().max(value.denom().bits()),
                ..RationalSize::default()
            },
            ExprView::Symbol(symbol) if symbol == self.variable => RationalSize {
                numerator: 1,
                denominator: 0,
                bits: 1,
            },
            ExprView::Symbol(symbol) => {
                return Err(PyValueError::new_err(format!(
                    "rational inequality uses undeclared variable {}",
                    symbol.name()
                )));
            }
            ExprView::Add(terms) => self.fold(terms, depth, true)?,
            ExprView::Mul(factors) => self.fold(factors, depth, false)?,
            ExprView::Pow { base, exponent } => {
                let power = exponent
                    .magnitude()
                    .to_usize()
                    .filter(|&value| value <= self.limits.max_degree)
                    .ok_or_else(degree_limit)?;
                let base = self.bound(base, depth + 1)?;
                let (numerator, denominator) = if exponent.is_negative() {
                    (base.denominator, base.numerator)
                } else {
                    (base.numerator, base.denominator)
                };
                RationalSize {
                    numerator: numerator * power,
                    denominator: denominator * power,
                    bits: base.bits * power as u64,
                }
            }
            _ => return Err(PyValueError::new_err("expected a rational expression")),
        };
        self.check_size(&size)?;
        Ok(size)
    }

    fn fold(&mut self, operands: &[Expr], depth: usize, sum: bool) -> PyResult<RationalSize> {
        let mut size = RationalSize::default();
        for operand in operands {
            let rhs = self.bound(operand, depth + 1)?;
            size.numerator = if sum {
                (size.numerator + rhs.denominator).max(rhs.numerator + size.denominator)
            } else {
                size.numerator + rhs.numerator
            };
            size.denominator += rhs.denominator;
            size.bits += rhs.bits + u64::from(sum);
            self.check_size(&size)?;
        }
        Ok(size)
    }

    fn check_size(&self, size: &RationalSize) -> PyResult<()> {
        if size.numerator + size.denominator > self.limits.max_degree {
            return Err(degree_limit());
        }
        if size.bits > self.limits.algebraic.max_coefficient_bits {
            return Err(PyOverflowError::new_err(
                "rational inequality exceeds the coefficient size limit",
            ));
        }
        Ok(())
    }
}

fn degree_limit() -> PyErr {
    PyOverflowError::new_err("rational inequality exceeds the degree limit")
}
