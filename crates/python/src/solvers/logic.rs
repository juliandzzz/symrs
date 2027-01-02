//! Python interface to propositional formulas and SAT queries.

use std::collections::BTreeMap;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use symrs::math::logic::{self, BoolExpr};

use crate::core::latex::{inline_math, symbol_latex};

type Model = BTreeMap<String, bool>;

/// Immutable propositional formula. Equality compares structure, not truth tables.
#[pyclass(frozen, eq, hash, name = "BoolExpr", module = "symrs.logic")]
#[derive(PartialEq, Eq, Hash)]
pub(crate) struct PyBoolExpr(pub(crate) BoolExpr);

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyBoolExpr>()?;
    module.add_function(wrap_pyfunction!(satisfiable, module)?)?;
    module.add_function(wrap_pyfunction!(all_models, module)?)?;
    module.add_function(wrap_pyfunction!(is_tautology, module)?)?;
    module.add_function(wrap_pyfunction!(is_equivalent, module)?)?;
    module.add_function(wrap_pyfunction!(entails, module)?)?;
    module.add_function(wrap_pyfunction!(simplify_logic, module)?)?;
    module.add_function(wrap_pyfunction!(sop_form, module)?)?;
    module.add_function(wrap_pyfunction!(pos_form, module)?)
}

#[pymethods]
impl PyBoolExpr {
    /// Constructs a Boolean variable with the given name.
    #[staticmethod]
    fn var(name: String) -> Self {
        Self(BoolExpr::var(name))
    }

    #[staticmethod]
    fn true_() -> Self {
        Self(BoolExpr::True)
    }

    #[staticmethod]
    fn false_() -> Self {
        Self(BoolExpr::False)
    }

    /// Constructs material implication, self → consequent.
    fn implies(&self, consequent: &Self) -> Self {
        Self(self.0.clone().implies(consequent.0.clone()))
    }

    /// Constructs a formula asserting that the operands have equal truth values.
    fn equivalent(&self, other: &Self) -> Self {
        Self(self.0.clone().equivalent(other.0.clone()))
    }

    /// Evaluates under a possibly partial assignment, returning None if unknown.
    fn eval(&self, assignment: Model) -> Option<bool> {
        self.0.eval(&assignment)
    }

    /// Converts the formula to negation normal form.
    fn to_nnf(&self, py: Python<'_>) -> Self {
        Self(py.detach(|| self.0.to_nnf()))
    }

    /// Converts the formula to equivalent conjunctive normal form.
    fn to_cnf(&self, py: Python<'_>) -> Self {
        Self(py.detach(|| self.0.to_cnf()))
    }

    /// Converts the formula to equivalent disjunctive normal form.
    fn to_dnf(&self, py: Python<'_>) -> Self {
        Self(py.detach(|| self.0.to_dnf()))
    }

    fn __invert__(&self) -> Self {
        Self(self.0.clone().negated())
    }

    fn __and__(&self, other: &Self) -> Self {
        Self(BoolExpr::and([self.0.clone(), other.0.clone()]))
    }

    fn __or__(&self, other: &Self) -> Self {
        Self(BoolExpr::or([self.0.clone(), other.0.clone()]))
    }

    fn __xor__(&self, other: &Self) -> Self {
        Self(BoolExpr::xor([self.0.clone(), other.0.clone()]))
    }

    fn __bool__(&self) -> PyResult<bool> {
        match self.0 {
            BoolExpr::True => Ok(true),
            BoolExpr::False => Ok(false),
            _ => Err(PyTypeError::new_err(
                "a symbolic BoolExpr has no Python truth value; use eval or a SAT query",
            )),
        }
    }

    fn __repr__(&self) -> String {
        format!("BoolExpr({:?})", self.0)
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&Self::latex_body(&self.0))
    }
}

impl PyBoolExpr {
    pub(crate) fn latex_body(expression: &BoolExpr) -> String {
        use BoolExpr::*;

        let binary = |left: &BoolExpr, op: &str, right: &BoolExpr| {
            format!(
                r"\left({} {op} {}\right)",
                Self::latex_body(left),
                Self::latex_body(right)
            )
        };
        match expression {
            True => r"\top".into(),
            False => r"\bot".into(),
            Var(name) => symbol_latex(name),
            Not(operand) => format!(r"\neg {}", Self::latex_body(operand)),
            And(operands) => boolean_junction(operands, r" \land ", r"\top"),
            Or(operands) => boolean_junction(operands, r" \lor ", r"\bot"),
            Xor(operands) => boolean_junction(operands, r" \oplus ", r"\bot"),
            Implies(left, right) => binary(left, r"\to", right),
            Equivalent(left, right) => binary(left, r"\leftrightarrow", right),
        }
    }
}

/// Returns a satisfying assignment, or None if the formula is unsatisfiable.
#[pyfunction]
fn satisfiable(py: Python<'_>, expr: &PyBoolExpr) -> Option<Model> {
    py.detach(|| logic::satisfiable(&expr.0))
}

/// Lists satisfying assignments in solver order, optionally stopping at limit.
#[pyfunction]
#[pyo3(signature = (expr, limit=None))]
fn all_models(py: Python<'_>, expr: &PyBoolExpr, limit: Option<usize>) -> Vec<Model> {
    py.detach(|| logic::all_models(&expr.0, limit.unwrap_or(usize::MAX)))
}

/// Tests whether the formula is true under every assignment.
#[pyfunction]
fn is_tautology(py: Python<'_>, expr: &PyBoolExpr) -> bool {
    py.detach(|| logic::is_tautology(&expr.0))
}

/// Tests whether both formulas agree under every assignment.
#[pyfunction]
fn is_equivalent(py: Python<'_>, left: &PyBoolExpr, right: &PyBoolExpr) -> bool {
    py.detach(|| logic::is_equivalent(&left.0, &right.0))
}

/// Tests whether every model of premise is a model of conclusion.
#[pyfunction]
fn entails(py: Python<'_>, premise: &PyBoolExpr, conclusion: &PyBoolExpr) -> bool {
    py.detach(|| logic::entails(&premise.0, &conclusion.0))
}

/// Minimizes to SOP or POS; formulas with more than eight variables are unchanged.
#[pyfunction]
fn simplify_logic(py: Python<'_>, expr: &PyBoolExpr) -> PyBoolExpr {
    PyBoolExpr(py.detach(|| logic::simplify_logic(&expr.0)))
}

/// Builds a sum of products from true row indices and optional don't-care rows.
/// The first variable corresponds to the most significant row-index bit.
#[pyfunction]
#[pyo3(signature = (variables, minterms, dont_cares=None))]
fn sop_form(
    py: Python<'_>,
    variables: Vec<String>,
    minterms: Vec<usize>,
    dont_cares: Option<Vec<usize>>,
) -> PyResult<PyBoolExpr> {
    let expression =
        py.detach(|| logic::sop_form(&variables, &minterms, dont_cares.as_deref().unwrap_or(&[])));
    truth_table_result(expression)
}

/// Builds a product of sums using the same truth-table convention as sop_form.
#[pyfunction]
#[pyo3(signature = (variables, minterms, dont_cares=None))]
fn pos_form(
    py: Python<'_>,
    variables: Vec<String>,
    minterms: Vec<usize>,
    dont_cares: Option<Vec<usize>>,
) -> PyResult<PyBoolExpr> {
    let expression =
        py.detach(|| logic::pos_form(&variables, &minterms, dont_cares.as_deref().unwrap_or(&[])));
    truth_table_result(expression)
}

fn truth_table_result(expression: Option<BoolExpr>) -> PyResult<PyBoolExpr> {
    expression.map(PyBoolExpr).ok_or_else(|| {
        PyValueError::new_err(
            "invalid truth table: duplicate or too many variables, or conflicting or out-of-range rows",
        )
    })
}

fn boolean_junction(operands: &[BoolExpr], connective: &str, identity: &str) -> String {
    match operands {
        [] => identity.to_owned(),
        [only] => PyBoolExpr::latex_body(only),
        _ => format!(
            r"\left({}\right)",
            operands
                .iter()
                .map(PyBoolExpr::latex_body)
                .collect::<Vec<_>>()
                .join(connective)
        ),
    }
}
