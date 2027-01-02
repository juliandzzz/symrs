//! Exact univariate rational and semialgebraic solution sets.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use symrs::math::RationalInequalitySolution;
use symrs::math::solving::equations::inequalities::{AlgebraicSet, InputMode, solve_comparison};
use symrs::real_geometry::formula::RelationOp;

use super::roots::RealRoot;
use super::transcendental::PySymbolicSet;
use crate::core::PyExpr;
use crate::support::PyErrorMapping;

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
    expr.py()
        .detach(|| AlgebraicSet::from_cells(cells))
        .map(PySymbolicSet::from_algebraic_set)
        .map_err(PyErrorMapping::into_py_err)
}

fn solve_inequality(
    expr: &Bound<'_, PyAny>,
    var: &Bound<'_, PyAny>,
    op: &str,
    mode: InputMode,
) -> PyResult<RationalInequalitySolution> {
    let relation = match op {
        ">" => RelationOp::Gt,
        ">=" => RelationOp::Ge,
        "<" => RelationOp::Lt,
        "<=" => RelationOp::Le,
        "==" => RelationOp::Eq,
        "!=" => RelationOp::Ne,
        _ => return Err(PyValueError::new_err("op must be >, >=, <, <=, ==, or !=")),
    };
    let py = expr.py();
    let expr = PyExpr::coerce_expr(expr)?;
    let var = PyExpr::coerce_symbol(var)?;
    py.detach(|| solve_comparison(&expr, &var, relation, mode))
        .map_err(PyErrorMapping::into_py_err)
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs::Expr;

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
