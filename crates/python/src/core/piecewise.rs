//! Ordered real piecewise expressions at the Python boundary.

use std::collections::BTreeMap;

use num_rational::BigRational;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use symrs::math::PiecewiseEvaluation;
use symrs::{Assumptions, Expr, Piecewise, Predicate, Symbol};

use super::PyExpr;
use super::assumptions::{eval_real_sample, strip_symbol_declarations};
use super::latex::{inline_math, latex};
use crate::support::symrs_error;

#[pyclass(frozen, name = "Piecewise", module = "symrs")]
pub(super) struct PyPiecewise {
    inner: Piecewise,
    selectors: Vec<Selector>,
}

type BranchInput<'py> = (
    PyRef<'py, PyExpr>,
    String,
    PyRef<'py, PyExpr>,
    PyRef<'py, PyExpr>,
);

struct Selector {
    relation: Relation,
    left: Expr,
    right: Expr,
}

enum Relation {
    Equal,
    NotEqual,
    Greater,
    GreaterEqual,
    Less,
    LessEqual,
}

#[pymethods]
impl PyPiecewise {
    /// Constructs ordered `(value, relation, left, right)` branches and an optional default.
    #[new]
    #[pyo3(signature = (branches, default = None))]
    fn new(branches: Vec<BranchInput<'_>>, default: Option<PyRef<'_, PyExpr>>) -> PyResult<Self> {
        let branches = branches
            .into_iter()
            .map(|(value, relation, left, right)| {
                Ok((
                    value.inner.clone(),
                    Selector {
                        relation: Relation::parse(&relation)?,
                        left: left.inner.clone(),
                        right: right.inner.clone(),
                    },
                ))
            })
            .collect::<PyResult<Vec<_>>>()?;
        Self::from_branches(branches, default.map(|value| value.inner.clone()))
    }

    /// Evaluates only the first matching branch at the supplied real sample.
    fn eval_f64(&self, environment: &Bound<'_, PyDict>) -> PyResult<f64> {
        let bindings = PyExpr::real_bindings(environment)?;
        let value = self.select(&bindings)?;
        eval_real_sample(&value, bindings)
    }

    fn _sympy_branches(&self) -> Vec<(PyExpr, &'static str, PyExpr, PyExpr)> {
        self.inner
            .branches()
            .iter()
            .zip(&self.selectors)
            .map(|(branch, selector)| {
                (
                    PyExpr::from_expr(branch.value.clone()),
                    selector.relation.notation().0,
                    PyExpr::from_expr(selector.left.clone()),
                    PyExpr::from_expr(selector.right.clone()),
                )
            })
            .collect()
    }

    fn _sympy_default(&self) -> Option<PyExpr> {
        self.inner.default().cloned().map(PyExpr::from_expr)
    }

    fn _repr_latex_(&self) -> String {
        let mut cases = self
            .inner
            .branches()
            .iter()
            .zip(&self.selectors)
            .map(|(branch, selector)| {
                format!(
                    "{} & {} {} {}",
                    latex(&branch.value),
                    latex(&selector.left),
                    selector.relation.notation().1,
                    latex(&selector.right),
                )
            })
            .collect::<Vec<_>>();
        if let Some(value) = self.inner.default() {
            cases.push(format!(r"{} & \text{{otherwise}}", latex(value)));
        }
        inline_math(&format!(
            r"\begin{{cases}}{}\end{{cases}}",
            cases.join(r" \\ ")
        ))
    }
}

impl PyPiecewise {
    fn from_branches(branches: Vec<(Expr, Selector)>, default: Option<Expr>) -> PyResult<Self> {
        let mut selectors = Vec::with_capacity(branches.len());
        let inner = Piecewise::new(
            branches.into_iter().map(|(value, selector)| {
                let predicate = selector.predicate();
                selectors.push(selector);
                (value, predicate)
            }),
            default,
        )
        .map_err(symrs_error)?;
        Ok(Self { inner, selectors })
    }

    fn select(&self, bindings: &BTreeMap<Symbol, BigRational>) -> PyResult<Expr> {
        let mut facts = Assumptions::new();
        for (symbol, value) in bindings {
            facts
                .assume(
                    Predicate::equal(
                        Expr::symbol(symbol),
                        Expr::from_normalized_rational(value.clone()),
                    ),
                    true,
                )
                .map_err(symrs_error)?;
        }
        match self.inner.evaluate(&facts) {
            PiecewiseEvaluation::Selected {
                branch_index,
                value,
                ..
            } => {
                let tested = branch_index.map_or(self.selectors.len(), |index| index + 1);
                let conditions = self.selectors[..tested]
                    .iter()
                    .flat_map(|selector| [&selector.left, &selector.right])
                    .flat_map(|operand| operand.domain_conditions().iter().cloned());
                Ok(value.with_conditions(conditions))
            }
            PiecewiseEvaluation::Conditional { .. } => Err(PyValueError::new_err(
                "piecewise branch condition is undecidable at this sample",
            )),
            PiecewiseEvaluation::Undefined { .. } => Err(PyValueError::new_err(
                "no piecewise branch is defined at this sample",
            )),
        }
    }
}

impl Selector {
    fn predicate(&self) -> Predicate {
        let left = strip_symbol_declarations(&self.left);
        let right = strip_symbol_declarations(&self.right);
        match self.relation {
            Relation::Equal => Predicate::equal(left, right),
            Relation::NotEqual => Predicate::not_equal(left, right),
            Relation::Greater => Predicate::positive(left - right),
            Relation::GreaterEqual => Predicate::nonnegative(left - right),
            Relation::Less => Predicate::negative(left - right),
            Relation::LessEqual => Predicate::nonpositive(left - right),
        }
    }
}

impl Relation {
    fn parse(name: &str) -> PyResult<Self> {
        match name {
            "eq" => Ok(Self::Equal),
            "ne" => Ok(Self::NotEqual),
            "gt" => Ok(Self::Greater),
            "ge" => Ok(Self::GreaterEqual),
            "lt" => Ok(Self::Less),
            "le" => Ok(Self::LessEqual),
            _ => Err(PyValueError::new_err(format!(
                "unsupported branch relation {name:?}"
            ))),
        }
    }

    fn notation(&self) -> (&'static str, &'static str) {
        match self {
            Self::Equal => ("==", "="),
            Self::NotEqual => ("!=", r"\ne"),
            Self::Greater => (">", ">"),
            Self::GreaterEqual => (">=", r"\ge"),
            Self::Less => ("<", "<"),
            Self::LessEqual => ("<=", r"\le"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_match_does_not_evaluate_singular_inactive_value() {
        let x = Expr::symbol("x");
        let selector = |relation| Selector {
            relation,
            left: x.clone(),
            right: Expr::integer(0),
        };
        let source = PyPiecewise::from_branches(
            vec![
                (
                    Expr::pow(x.clone(), -1).unwrap(),
                    selector(Relation::Greater),
                ),
                (Expr::integer(-1), selector(Relation::Less)),
            ],
            Some(Expr::integer(0)),
        )
        .unwrap();
        let sample = |n: i32| {
            source
                .select(&BTreeMap::from([(
                    Symbol::new("x"),
                    BigRational::from_integer(n.into()),
                )]))
                .unwrap()
        };
        assert_eq!(sample(-2), Expr::integer(-1));
        assert_eq!(sample(0), Expr::integer(0));
        assert!(!sample(2).domain_conditions().is_empty());
    }
}
