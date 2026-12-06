//! Exact univariate rational and semialgebraic solution sets.

use num_traits::{One, Signed, ToPrimitive};
use pyo3::exceptions::{PyNotImplementedError, PyOverflowError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyModule;
use symrs::{
    DomainCondition, Expr, ExprView, Polynomial, PolynomialConstraint, PolynomialRelation,
    RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE, REAL_RATIONAL_POWER_DOMAIN_PREDICATE,
    RationalFunction, RationalInequalityError, RationalInequalityLimits,
    RationalInequalitySolution, RealAlgebraicError, Symbol,
    real_geometry::{CadLimits, GeometryError, formula::RelationOp},
    solve_rational_inequalities,
};

use super::roots::RealRoot;
use super::transcendental::PySymbolicSet;
use crate::core::PyExpr;
use crate::solvers::solve::semialgebraic;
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
    let solution = solve_inequality(expr, var, op, InputMode::Rational)?;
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
    let cells = solve_inequality(expr, var, op, InputMode::RealSet)?;
    Ok(expr
        .py()
        .detach(|| PySymbolicSet::from_algebraic_cells(cells)))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum InputMode {
    Rational,
    RealSet,
}

fn solve_inequality(
    expr: &Bound<'_, PyAny>,
    var: &Bound<'_, PyAny>,
    op: &str,
    mode: InputMode,
) -> PyResult<RationalInequalitySolution> {
    let (polynomial_relation, formula_relation) = match op {
        ">" => (PolynomialRelation::Greater, RelationOp::Gt),
        ">=" => (PolynomialRelation::GreaterOrEqual, RelationOp::Ge),
        "<" => (PolynomialRelation::Less, RelationOp::Lt),
        "<=" => (PolynomialRelation::LessOrEqual, RelationOp::Le),
        "==" => (PolynomialRelation::Equal, RelationOp::Eq),
        "!=" => (PolynomialRelation::NotEqual, RelationOp::Ne),
        _ => return Err(PyValueError::new_err("op must be >, >=, <, <=, ==, or !=")),
    };
    let py = expr.py();
    let expr = PyExpr::coerce_expr(expr)?;
    let var = PyExpr::coerce_symbol(var)?;
    py.detach(|| solve_comparison(&expr, &var, polynomial_relation, formula_relation, mode))
}

fn solve_comparison(
    expr: &Expr,
    var: &Symbol,
    polynomial_relation: PolynomialRelation,
    formula_relation: RelationOp,
    mode: InputMode,
) -> PyResult<RationalInequalitySolution> {
    let budget = ComparisonInputBudget {
        variable: var,
        limits: RationalInequalityLimits::default(),
        nodes: 0,
        mode,
        requires_formula: false,
    };
    match budget.check(expr)? {
        CheckedInput::Rational(holes) => {
            let constraints = lower_rational_constraints(expr, holes, polynomial_relation)?;
            solve_rational_inequalities(&constraints).map_err(|error| match error {
                RationalInequalityError::ResourceLimit(_) => {
                    PyOverflowError::new_err(error.to_string())
                }
                _ => symrs_error(error),
            })
        }
        CheckedInput::RealFormula => {
            semialgebraic::compare(expr, &Expr::integer(0), formula_relation)?
                .solve_real_set(var, CadLimits::default())
                .map_err(|error| match error {
                    GeometryError::ResourceLimit { .. }
                    | GeometryError::RealAlgebraic(RealAlgebraicError::ResourceLimit { .. }) => {
                        PyOverflowError::new_err(error.to_string())
                    }
                    _ => symrs_error(error),
                })
        }
    }
}

fn lower_rational_constraints(
    expression: &Expr,
    holes: Vec<&Expr>,
    relation: PolynomialRelation,
) -> PyResult<Vec<PolynomialConstraint>> {
    let function = RationalFunction::from_expr_algebraic(expression).map_err(symrs_error)?;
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
    for argument in holes {
        let guard = RationalFunction::from_expr_algebraic(argument).map_err(symrs_error)?;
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

enum CheckedInput<'a> {
    Rational(Vec<&'a Expr>),
    RealFormula,
}

/// Bounds input before either algebraic lowering can expand the expression.
struct ComparisonInputBudget<'a> {
    variable: &'a Symbol,
    limits: RationalInequalityLimits,
    nodes: usize,
    mode: InputMode,
    requires_formula: bool,
}

/// Upper bounds on degrees and the bits of integer coefficient 1-norms
/// before cancellation, with rational coefficients cleared into the denominator.
#[derive(Default)]
struct RationalSize {
    numerator: usize,
    denominator: usize,
    bits: u64,
}

impl ComparisonInputBudget<'_> {
    fn check<'a>(mut self, expr: &'a Expr) -> PyResult<CheckedInput<'a>> {
        // The value and every source guard each lower to two rational constraints.
        if expr.domain_conditions().len() >= self.limits.max_constraints / 2 {
            return Err(PyOverflowError::new_err(
                "too many rational inequality domain guards",
            ));
        }
        self.bound(expr, 0)?;
        let mut holes = Vec::new();
        for condition in expr.domain_conditions() {
            match condition {
                DomainCondition::NonZero(argument) => {
                    self.bound(argument, 0)?;
                    holes.push(argument);
                }
                DomainCondition::Predicate { name, args }
                    if self.mode == InputMode::RealSet
                        && matches!(
                            name.as_ref(),
                            RATIONAL_POWER_NONNEGATIVE_DOMAIN_PREDICATE
                                | REAL_RATIONAL_POWER_DOMAIN_PREDICATE
                        ) =>
                {
                    self.requires_formula = true;
                    for argument in args {
                        self.bound(argument, 0)?;
                    }
                }
                _ => {
                    return Err(PyNotImplementedError::new_err(
                        "rational inequalities support only nonzero source domain guards",
                    ));
                }
            }
        }
        Ok(if self.requires_formula {
            CheckedInput::RealFormula
        } else {
            CheckedInput::Rational(holes)
        })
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
            ExprView::Function {
                function,
                args: [argument],
            } if self.mode == InputMode::RealSet
                && matches!(function.name(), "Abs" | "abs" | "Sqrt" | "sqrt") =>
            {
                self.requires_formula = true;
                self.bound(argument, depth + 1)?
            }
            ExprView::RationalPow { base, exponent }
                if self.mode == InputMode::RealSet
                    && exponent.numer().is_one()
                    && exponent.denom() == &2.into() =>
            {
                self.requires_formula = true;
                let mut size = self.bound(base, depth + 1)?;
                size.numerator = size.numerator.max(1);
                size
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

#[cfg(test)]
mod tests {
    use super::*;

    fn sqrt(argument: Expr) -> Expr {
        Expr::pow_rational(argument, num_rational::BigRational::new(1.into(), 2.into())).unwrap()
    }

    fn abs(argument: Expr) -> Expr {
        Expr::apply("Abs", [argument])
    }

    fn solve_set<'py>(py: Python<'py>, expr: Expr, op: &str) -> Bound<'py, PyAny> {
        let expr = Bound::new(py, PyExpr::from_expr(expr)).unwrap();
        let x = Bound::new(py, PyExpr::from_expr(Expr::symbol("x"))).unwrap();
        let result = _solve_rational_set(expr.as_any(), x.as_any(), op).unwrap();
        Bound::new(py, result).unwrap().into_any()
    }

    fn membership<const N: usize>(set: &Bound<'_, PyAny>, values: [i64; N]) -> [bool; N] {
        values.map(|value| {
            set.call_method1("contains", (value,))
                .unwrap()
                .extract()
                .unwrap()
        })
    }

    #[test]
    fn affine_absolute_value_equation_retains_only_the_valid_branches() {
        Python::initialize();
        Python::attach(|py| {
            let magnitude = abs(Expr::integer(2) - Expr::integer(2) * Expr::symbol("x"));
            let set = solve_set(py, magnitude.clone() - Expr::integer(4), "==");
            let data = set.call_method0("as_dict").unwrap();
            assert_eq!(
                data.get_item("kind").unwrap().extract::<String>().unwrap(),
                "finite"
            );
            assert_eq!(data.get_item("elements").unwrap().len().unwrap(), 2);
            assert_eq!(
                membership(&set, [-2, -1, 0, 1, 2, 3, 4]),
                [false, true, false, false, false, true, false]
            );

            let zero = solve_set(py, magnitude.clone(), "==");
            assert_eq!(membership(&zero, [-1, 1, 3]), [false, true, false]);
            let negative = solve_set(py, magnitude + Expr::integer(4), "==");
            assert_eq!(
                negative
                    .call_method0("as_dict")
                    .unwrap()
                    .get_item("kind")
                    .unwrap()
                    .extract::<String>()
                    .unwrap(),
                "empty"
            );
        });
    }

    #[test]
    fn square_root_comparison_keeps_both_closed_boundaries_and_original_holes() {
        Python::initialize();
        Python::attach(|py| {
            let x = Expr::symbol("x");
            let set = solve_set(py, sqrt(x.clone()) - Expr::integer(2), "<=");
            let data = set.call_method0("as_dict").unwrap();
            assert_eq!(
                data.get_item("kind").unwrap().extract::<String>().unwrap(),
                "interval"
            );
            for endpoint in ["left_open", "right_open"] {
                assert!(!data.get_item(endpoint).unwrap().extract::<bool>().unwrap());
            }
            assert_eq!(
                membership(&set, [-1, 0, 1, 3, 4, 5]),
                [false, true, true, true, true, false]
            );

            let pole = x.clone() - Expr::integer(1);
            let one_with_hole = pole.clone() * Expr::pow(pole, -1).unwrap();
            let result = solve_set(py, sqrt(x) + one_with_hole - Expr::integer(3), "<=");
            assert_eq!(
                membership(&result, [-1, 0, 1, 2, 4, 5]),
                [false, true, false, true, true, false]
            );
        });
    }

    #[test]
    fn square_root_comparison_guards_squaring_for_every_operator() {
        Python::initialize();
        Python::attach(|py| {
            let x = Expr::symbol("x");
            let residual = sqrt(x.clone()) - (x - Expr::integer(2));
            for (op, expected) in [
                ("<", [false, false, false, false, false, true]),
                ("<=", [false, false, false, false, true, true]),
                ("==", [false, false, false, false, true, false]),
                ("!=", [false, true, true, true, false, true]),
                (">=", [false, true, true, true, true, false]),
                (">", [false, true, true, true, false, false]),
            ] {
                let set = solve_set(py, residual.clone(), op);
                assert_eq!(membership(&set, [-1, 0, 1, 2, 4, 5]), expected, "{op}");
            }
        });
    }
}
