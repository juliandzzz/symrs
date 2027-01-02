//! Exact integer and field projection, Boolean games, and Craig interpolation.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use pyo3::prelude::*;
use symrs::{Expr, Polynomial};
use symrs_logic::qe::{
    self, AcfFormula, LinearTerm, PresburgerAtom, PresburgerFormula, QbfDecision, QbfFormula,
    QbfStrategy,
};

use super::PyLogicLimits;
use crate::algebra::poly::PyPolynomial;
use crate::coerce::{self, Variable};
use crate::core::latex::{inline_math, latex, symbol_latex};
use crate::solvers::PyBoolExpr;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyLinearTerm>()?;
    module.add_class::<PyPresburgerFormula>()?;
    module.add_class::<PyAcfFormula>()?;
    module.add_class::<PyQbfFormula>()?;
    module.add_class::<PyQbfDecision>()?;
    module.add_class::<PyQbfStrategy>()?;
    module.add_function(wrap_pyfunction!(eliminate_presburger, module)?)?;
    module.add_function(wrap_pyfunction!(decide_presburger, module)?)?;
    module.add_function(wrap_pyfunction!(existential_witness, module)?)?;
    module.add_function(wrap_pyfunction!(existential_witnesses, module)?)?;
    module.add_function(wrap_pyfunction!(eliminate_acf, module)?)?;
    module.add_function(wrap_pyfunction!(decide_acf, module)?)?;
    module.add_function(wrap_pyfunction!(decide_qbf, module)?)?;
    module.add_function(wrap_pyfunction!(verify_qbf_certificate, module)?)?;
    module.add_function(wrap_pyfunction!(craig_interpolant, module)?)?;
    module.add_function(wrap_pyfunction!(verify_interpolant, module)?)
}

/// Affine integer form: a constant plus a sum of named variables with coefficients.
///
/// Parameters
/// ----------
/// constant : int, optional
///     Constant term (default zero).
/// coefficients : dict[str, int], optional
///     Map from variable names to arbitrary-precision integer coefficients.
#[pyclass(frozen, eq, name = "LinearTerm", module = "symrs.logic.qe")]
#[derive(PartialEq, Eq)]
struct PyLinearTerm(LinearTerm);

#[pymethods]
impl PyLinearTerm {
    #[new]
    #[pyo3(signature = (constant=None, coefficients=None))]
    fn new(constant: Option<BigInt>, coefficients: Option<BTreeMap<String, BigInt>>) -> Self {
        Self(LinearTerm::new(
            constant.unwrap_or_default(),
            coefficients.unwrap_or_default(),
        ))
    }

    /// Construct a term with coefficient one for the given variable.
    #[staticmethod]
    fn variable(variable: Variable) -> Self {
        Self(LinearTerm::variable(variable.0))
    }

    /// Constant summand.
    #[getter]
    fn constant(&self) -> BigInt {
        self.0.constant_part().clone()
    }

    /// Nonzero coefficients keyed by variable name.
    #[getter]
    fn coefficients(&self) -> BTreeMap<String, BigInt> {
        self.0
            .coefficients()
            .map(|(var, coefficient)| (var.name().to_owned(), coefficient.clone()))
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "LinearTerm(constant={}, coefficients={:?})",
            self.0.constant_part(),
            self.coefficients()
        )
    }
}

/// First-order formula over integers with affine comparisons and divisibility.
#[pyclass(frozen, eq, name = "PresburgerFormula", module = "symrs.logic.qe")]
#[derive(PartialEq, Eq)]
pub(crate) struct PyPresburgerFormula(PresburgerFormula);

impl PyPresburgerFormula {
    pub(crate) fn from_native(formula: PresburgerFormula) -> Self {
        Self(formula)
    }

    pub(crate) fn as_native(&self) -> &PresburgerFormula {
        &self.0
    }
}

#[pymethods]
impl PyPresburgerFormula {
    /// Construct a Boolean constant.
    #[staticmethod]
    fn truth(value: bool) -> Self {
        Self(if value {
            PresburgerFormula::True
        } else {
            PresburgerFormula::False
        })
    }

    /// Assert that two affine terms are equal.
    #[staticmethod]
    fn eq(left: &PyLinearTerm, right: &PyLinearTerm) -> Self {
        Self(PresburgerFormula::eq(&left.0, &right.0))
    }

    /// Assert that the first affine term is at most the second.
    #[staticmethod]
    fn le(left: &PyLinearTerm, right: &PyLinearTerm) -> Self {
        Self(PresburgerFormula::le(&left.0, &right.0))
    }

    /// Assert that the first affine term is strictly less than the second.
    #[staticmethod]
    fn lt(left: &PyLinearTerm, right: &PyLinearTerm) -> Self {
        Self(PresburgerFormula::lt(&left.0, &right.0))
    }

    /// Assert that the given integer divides the affine term.
    #[staticmethod]
    fn divides(divisor: BigInt, term: &PyLinearTerm) -> Self {
        Self(PresburgerFormula::divides(divisor, term.0.clone()))
    }

    /// Conjoin all operands (an empty conjunction is true).
    #[staticmethod]
    fn all_of(operands: Vec<PyRef<'_, Self>>) -> Self {
        Self(PresburgerFormula::And(
            operands
                .into_iter()
                .map(|operand| operand.0.clone())
                .collect(),
        ))
    }

    /// Disjoin all operands (an empty disjunction is false).
    #[staticmethod]
    fn any_of(operands: Vec<PyRef<'_, Self>>) -> Self {
        Self(PresburgerFormula::Or(
            operands
                .into_iter()
                .map(|operand| operand.0.clone())
                .collect(),
        ))
    }

    /// Construct material implication.
    fn implies(&self, consequent: &Self) -> Self {
        Self(PresburgerFormula::Implies(
            Box::new(self.0.clone()),
            Box::new(consequent.0.clone()),
        ))
    }

    /// Bind an integer variable existentially.
    #[staticmethod]
    fn exists(variable: Variable, body: &Self) -> Self {
        Self(PresburgerFormula::exists(variable.0, body.0.clone()))
    }

    /// Bind an integer variable universally.
    #[staticmethod]
    fn forall(variable: Variable, body: &Self) -> Self {
        Self(PresburgerFormula::forall(variable.0, body.0.clone()))
    }

    /// Top-level connective, quantifier, constant or predicate name.
    #[getter]
    fn kind(&self) -> &'static str {
        match &self.0 {
            PresburgerFormula::True => "true",
            PresburgerFormula::False => "false",
            PresburgerFormula::Atom(PresburgerAtom::Eq(_)) => "eq",
            PresburgerFormula::Atom(PresburgerAtom::Le(_)) => "le",
            PresburgerFormula::Atom(PresburgerAtom::Lt(_)) => "lt",
            PresburgerFormula::Atom(PresburgerAtom::Divides(..)) => "divides",
            PresburgerFormula::Not(_) => "not",
            PresburgerFormula::And(_) => "and",
            PresburgerFormula::Or(_) => "or",
            PresburgerFormula::Implies(..) => "implies",
            PresburgerFormula::Exists(..) => "exists",
            PresburgerFormula::ForAll(..) => "forall",
        }
    }

    /// Immediate subformulas, in operand order.
    #[getter]
    fn operands(&self) -> Vec<Self> {
        let formulas = match &self.0 {
            PresburgerFormula::And(operands) | PresburgerFormula::Or(operands) => operands,
            PresburgerFormula::Not(body)
            | PresburgerFormula::Exists(_, body)
            | PresburgerFormula::ForAll(_, body) => return vec![Self(body.as_ref().clone())],
            PresburgerFormula::Implies(left, right) => {
                return vec![Self(left.as_ref().clone()), Self(right.as_ref().clone())];
            }
            _ => return Vec::new(),
        };
        formulas.iter().cloned().map(Self).collect()
    }

    /// Bound variable of a quantifier, or None for any other node.
    #[getter]
    fn variable(&self) -> Option<&str> {
        match &self.0 {
            PresburgerFormula::Exists(var, _) | PresburgerFormula::ForAll(var, _) => {
                Some(var.name())
            }
            _ => None,
        }
    }

    /// Affine term of an atom, compared with zero or tested for divisibility.
    #[getter]
    fn term(&self) -> Option<PyLinearTerm> {
        match &self.0 {
            PresburgerFormula::Atom(
                PresburgerAtom::Le(term)
                | PresburgerAtom::Lt(term)
                | PresburgerAtom::Eq(term)
                | PresburgerAtom::Divides(_, term),
            ) => Some(PyLinearTerm(term.clone())),
            _ => None,
        }
    }

    /// Integer divisor of a divisibility atom, or None for any other node.
    #[getter]
    fn divisor(&self) -> Option<BigInt> {
        match &self.0 {
            PresburgerFormula::Atom(PresburgerAtom::Divides(divisor, _)) => Some(divisor.clone()),
            _ => None,
        }
    }

    fn __invert__(&self) -> Self {
        Self(PresburgerFormula::Not(Box::new(self.0.clone())))
    }

    fn __and__(&self, other: &Self) -> Self {
        Self(PresburgerFormula::And(vec![
            self.0.clone(),
            other.0.clone(),
        ]))
    }

    fn __or__(&self, other: &Self) -> Self {
        Self(PresburgerFormula::Or(vec![self.0.clone(), other.0.clone()]))
    }

    fn __repr__(&self) -> String {
        format!("PresburgerFormula({:?})", self.0)
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&presburger_latex(&self.0))
    }
}

/// First-order formula over an algebraically closed field of characteristic zero.
#[pyclass(frozen, eq, name = "AcfFormula", module = "symrs.logic.qe")]
#[derive(PartialEq, Eq)]
struct PyAcfFormula(AcfFormula);

#[pymethods]
impl PyAcfFormula {
    /// Construct a Boolean constant.
    #[staticmethod]
    fn truth(value: bool) -> Self {
        Self(if value {
            AcfFormula::True
        } else {
            AcfFormula::False
        })
    }

    /// Assert that the polynomial is zero.
    #[staticmethod]
    fn eq(polynomial: &Bound<'_, PyAny>) -> PyResult<Self> {
        acf_polynomial(polynomial).map(|p| Self(AcfFormula::Eq(p)))
    }

    /// Assert that the polynomial is nonzero.
    #[staticmethod]
    fn ne(polynomial: &Bound<'_, PyAny>) -> PyResult<Self> {
        acf_polynomial(polynomial).map(|p| Self(AcfFormula::Ne(p)))
    }

    /// Conjoin all operands (an empty conjunction is true).
    #[staticmethod]
    fn all_of(operands: Vec<PyRef<'_, Self>>) -> Self {
        Self(AcfFormula::And(
            operands
                .into_iter()
                .map(|operand| operand.0.clone())
                .collect(),
        ))
    }

    /// Disjoin all operands (an empty disjunction is false).
    #[staticmethod]
    fn any_of(operands: Vec<PyRef<'_, Self>>) -> Self {
        Self(AcfFormula::Or(
            operands
                .into_iter()
                .map(|operand| operand.0.clone())
                .collect(),
        ))
    }

    /// Construct material implication.
    fn implies(&self, consequent: &Self) -> Self {
        Self(AcfFormula::Implies(
            Box::new(self.0.clone()),
            Box::new(consequent.0.clone()),
        ))
    }

    /// Bind a field variable existentially.
    #[staticmethod]
    fn exists(variable: Variable, body: &Self) -> Self {
        Self(AcfFormula::exists(variable.0, body.0.clone()))
    }

    /// Bind a field variable universally.
    #[staticmethod]
    fn forall(variable: Variable, body: &Self) -> Self {
        Self(AcfFormula::forall(variable.0, body.0.clone()))
    }

    /// Top-level connective, quantifier, constant or predicate name.
    #[getter]
    fn kind(&self) -> &'static str {
        match &self.0 {
            AcfFormula::True => "true",
            AcfFormula::False => "false",
            AcfFormula::Eq(_) => "eq",
            AcfFormula::Ne(_) => "ne",
            AcfFormula::Not(_) => "not",
            AcfFormula::And(_) => "and",
            AcfFormula::Or(_) => "or",
            AcfFormula::Implies(..) => "implies",
            AcfFormula::Exists(..) => "exists",
            AcfFormula::ForAll(..) => "forall",
        }
    }

    /// Immediate subformulas, in operand order.
    #[getter]
    fn operands(&self) -> Vec<Self> {
        let formulas = match &self.0 {
            AcfFormula::And(operands) | AcfFormula::Or(operands) => operands,
            AcfFormula::Not(body) | AcfFormula::Exists(_, body) | AcfFormula::ForAll(_, body) => {
                return vec![Self(body.as_ref().clone())];
            }
            AcfFormula::Implies(left, right) => {
                return vec![Self(left.as_ref().clone()), Self(right.as_ref().clone())];
            }
            _ => return Vec::new(),
        };
        formulas.iter().cloned().map(Self).collect()
    }

    /// Bound variable of a quantifier, or None for any other node.
    #[getter]
    fn variable(&self) -> Option<&str> {
        match &self.0 {
            AcfFormula::Exists(var, _) | AcfFormula::ForAll(var, _) => Some(var.name()),
            _ => None,
        }
    }

    /// Polynomial of an atomic equality or disequality, otherwise None.
    #[getter]
    fn polynomial(&self, py: Python<'_>) -> PyResult<Option<PyPolynomial>> {
        match &self.0 {
            AcfFormula::Eq(p) | AcfFormula::Ne(p) => py
                .detach(|| PyPolynomial::from_polynomial(p.clone(), p.variables().to_vec()))
                .map(Some),
            _ => Ok(None),
        }
    }

    fn __invert__(&self) -> Self {
        Self(AcfFormula::Not(Box::new(self.0.clone())))
    }

    fn __and__(&self, other: &Self) -> Self {
        Self(AcfFormula::And(vec![self.0.clone(), other.0.clone()]))
    }

    fn __or__(&self, other: &Self) -> Self {
        Self(AcfFormula::Or(vec![self.0.clone(), other.0.clone()]))
    }

    fn __repr__(&self) -> String {
        format!("AcfFormula({:?})", self.0)
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&acf_latex(&self.0))
    }
}

/// Boolean game formula built from existing propositional BoolExpr leaves.
#[pyclass(frozen, eq, name = "QbfFormula", module = "symrs.logic.qe")]
#[derive(PartialEq, Eq)]
struct PyQbfFormula(QbfFormula);

#[pymethods]
impl PyQbfFormula {
    /// Embed an ordinary propositional formula as a leaf.
    #[staticmethod]
    fn matrix(expression: &PyBoolExpr) -> Self {
        Self(QbfFormula::Matrix(expression.0.clone()))
    }

    /// Conjoin all operands (an empty conjunction is true).
    #[staticmethod]
    fn all_of(operands: Vec<PyRef<'_, Self>>) -> Self {
        Self(QbfFormula::And(
            operands
                .into_iter()
                .map(|operand| operand.0.clone())
                .collect(),
        ))
    }

    /// Disjoin all operands (an empty disjunction is false).
    #[staticmethod]
    fn any_of(operands: Vec<PyRef<'_, Self>>) -> Self {
        Self(QbfFormula::Or(
            operands
                .into_iter()
                .map(|operand| operand.0.clone())
                .collect(),
        ))
    }

    /// Bind a Boolean variable existentially.
    #[staticmethod]
    fn exists(variable: String, body: &Self) -> Self {
        Self(QbfFormula::Exists(variable, Box::new(body.0.clone())))
    }

    /// Bind a Boolean variable universally.
    #[staticmethod]
    fn forall(variable: String, body: &Self) -> Self {
        Self(QbfFormula::ForAll(variable, Box::new(body.0.clone())))
    }

    fn __invert__(&self) -> Self {
        Self(QbfFormula::Not(Box::new(self.0.clone())))
    }

    fn __and__(&self, other: &Self) -> Self {
        Self(QbfFormula::And(vec![self.0.clone(), other.0.clone()]))
    }

    fn __or__(&self, other: &Self) -> Self {
        Self(QbfFormula::Or(vec![self.0.clone(), other.0.clone()]))
    }

    fn __repr__(&self) -> String {
        format!("QbfFormula({:?})", self.0)
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&qbf_latex(&self.0))
    }
}

/// Truth value and a strategy for the winning player of a closed Boolean game.
#[pyclass(frozen, eq, name = "QbfDecision", module = "symrs.logic.qe")]
#[derive(PartialEq, Eq)]
struct PyQbfDecision(QbfDecision);

#[pymethods]
impl PyQbfDecision {
    /// Truth value of the sentence (false means the falsifier wins).
    #[getter]
    fn value(&self) -> bool {
        self.0.value
    }

    /// Independently replayable strategy of the winning player.
    #[getter]
    fn strategy(&self) -> PyQbfStrategy {
        PyQbfStrategy(self.0.strategy.clone())
    }
}

/// Node of a Boolean-game certificate.
#[pyclass(frozen, eq, name = "QbfStrategy", module = "symrs.logic.qe")]
#[derive(PartialEq, Eq)]
struct PyQbfStrategy(QbfStrategy);

#[pymethods]
impl PyQbfStrategy {
    /// Move and child pairs, or None for a terminal node.
    ///
    /// Branches 0 and 1 choose false and true for quantifiers. At
    /// conjunctions and disjunctions they are zero-based operand indices.
    #[getter]
    fn moves(&self) -> Option<Vec<(usize, Self)>> {
        match &self.0 {
            QbfStrategy::Leaf => None,
            QbfStrategy::Moves(moves) => Some(
                moves
                    .iter()
                    .map(|(index, strategy)| (*index, Self(strategy.clone())))
                    .collect(),
            ),
        }
    }
}

/// Eliminate integer quantifiers by Cooper projection, preserving free variables.
#[pyfunction]
#[pyo3(signature = (formula, *, limits=None))]
fn eliminate_presburger(
    py: Python<'_>,
    formula: &PyPresburgerFormula,
    limits: Option<&PyLogicLimits>,
) -> PyResult<PyPresburgerFormula> {
    py.detach(|| qe::eliminate_presburger(&formula.0, &PyLogicLimits::native(limits)))
        .map(PyPresburgerFormula)
        .map_err(symrs_error)
}

/// Decide an integer sentence; formulas with free variables are rejected.
#[pyfunction]
#[pyo3(signature = (formula, *, limits=None))]
fn decide_presburger(
    py: Python<'_>,
    formula: &PyPresburgerFormula,
    limits: Option<&PyLogicLimits>,
) -> PyResult<bool> {
    py.detach(|| qe::decide_presburger(&formula.0, &PyLogicLimits::native(limits)))
        .map_err(symrs_error)
}

/// Extract a witness for the outermost existential of a closed integer sentence.
///
/// Returns
/// -------
/// int or None
///     A satisfying integer, or None when no witness exists.
#[pyfunction]
#[pyo3(signature = (formula, *, limits=None))]
fn existential_witness(
    py: Python<'_>,
    formula: &PyPresburgerFormula,
    limits: Option<&PyLogicLimits>,
) -> PyResult<Option<BigInt>> {
    py.detach(|| qe::existential_witness(&formula.0, &PyLogicLimits::native(limits)))
        .map_err(symrs_error)
}

/// Extract jointly satisfying witnesses for the leading existential block.
///
/// Returns
/// -------
/// list of (str, int) or None
///     Name and value pairs in binder order, including shadowed names, or
///     None when the sentence is false.
#[pyfunction]
#[pyo3(signature = (formula, *, limits=None))]
fn existential_witnesses(
    py: Python<'_>,
    formula: &PyPresburgerFormula,
    limits: Option<&PyLogicLimits>,
) -> PyResult<Option<Vec<(String, BigInt)>>> {
    py.detach(|| {
        qe::existential_witnesses(&formula.0, &PyLogicLimits::native(limits)).map(|result| {
            result.map(|pairs| {
                pairs
                    .into_iter()
                    .map(|(var, value)| (var.name().to_owned(), value))
                    .collect()
            })
        })
    })
    .map_err(symrs_error)
}

/// Eliminate field quantifiers, preserving the constructible set, not just its closure.
#[pyfunction]
#[pyo3(signature = (formula, *, limits=None))]
fn eliminate_acf(
    py: Python<'_>,
    formula: &PyAcfFormula,
    limits: Option<&PyLogicLimits>,
) -> PyResult<PyAcfFormula> {
    py.detach(|| qe::eliminate_acf(&formula.0, &PyLogicLimits::native(limits)))
        .map(PyAcfFormula)
        .map_err(symrs_error)
}

/// Decide a closed sentence over algebraically closed fields of characteristic zero.
#[pyfunction]
#[pyo3(signature = (formula, *, limits=None))]
fn decide_acf(
    py: Python<'_>,
    formula: &PyAcfFormula,
    limits: Option<&PyLogicLimits>,
) -> PyResult<bool> {
    py.detach(|| qe::decide_acf(&formula.0, &PyLogicLimits::native(limits)))
        .map_err(symrs_error)
}

/// Decide a closed Boolean game and return a winning strategy certificate.
#[pyfunction]
#[pyo3(signature = (formula, *, limits=None))]
fn decide_qbf(
    py: Python<'_>,
    formula: &PyQbfFormula,
    limits: Option<&PyLogicLimits>,
) -> PyResult<PyQbfDecision> {
    py.detach(|| qe::decide_qbf(&formula.0, &PyLogicLimits::native(limits)))
        .map(PyQbfDecision)
        .map_err(symrs_error)
}

/// Replay a Boolean-game certificate without invoking search.
#[pyfunction]
#[pyo3(signature = (formula, decision, *, limits=None))]
fn verify_qbf_certificate(
    py: Python<'_>,
    formula: &PyQbfFormula,
    decision: &PyQbfDecision,
    limits: Option<&PyLogicLimits>,
) -> PyResult<bool> {
    py.detach(|| {
        qe::verify_qbf_certificate(&formula.0, &decision.0, &PyLogicLimits::native(limits))
    })
    .map_err(symrs_error)
}

/// Project an entailing premise onto the variables it shares with the conclusion.
///
/// Raises
/// ------
/// ValueError
///     The premise does not entail the conclusion, or a limit is exceeded.
#[pyfunction]
#[pyo3(signature = (premise, conclusion, *, limits=None))]
fn craig_interpolant(
    py: Python<'_>,
    premise: &PyBoolExpr,
    conclusion: &PyBoolExpr,
    limits: Option<&PyLogicLimits>,
) -> PyResult<PyBoolExpr> {
    py.detach(|| qe::craig_interpolant(&premise.0, &conclusion.0, &PyLogicLimits::native(limits)))
        .map(PyBoolExpr)
        .map_err(symrs_error)
}

/// Check shared vocabulary and both implications of a candidate interpolant.
#[pyfunction]
#[pyo3(signature = (premise, conclusion, interpolant, *, limits=None))]
fn verify_interpolant(
    py: Python<'_>,
    premise: &PyBoolExpr,
    conclusion: &PyBoolExpr,
    interpolant: &PyBoolExpr,
    limits: Option<&PyLogicLimits>,
) -> PyResult<bool> {
    py.detach(|| {
        qe::verify_interpolant(
            &premise.0,
            &conclusion.0,
            &interpolant.0,
            &PyLogicLimits::native(limits),
        )
    })
    .map_err(symrs_error)
}

fn acf_polynomial(value: &Bound<'_, PyAny>) -> PyResult<Polynomial> {
    match value.cast::<PyPolynomial>() {
        Ok(polynomial) => Ok(polynomial.get().as_polynomial().clone()),
        Err(_) => coerce::polynomial(value),
    }
}

fn presburger_latex(formula: &PresburgerFormula) -> String {
    use PresburgerFormula::*;

    match formula {
        True => r"\top".into(),
        False => r"\bot".into(),
        Atom(atom) => match atom {
            PresburgerAtom::Le(term) => format!(r"{} \le 0", linear_term_latex(term)),
            PresburgerAtom::Eq(term) => format!("{} = 0", linear_term_latex(term)),
            PresburgerAtom::Lt(term) => format!("{} < 0", linear_term_latex(term)),
            PresburgerAtom::Divides(divisor, term) => {
                format!(r"{divisor} \mid {}", linear_term_latex(term))
            }
        },
        Not(body) => format!(r"\neg\left({}\right)", presburger_latex(body)),
        And(items) => junction_latex(items, presburger_latex, r" \land ", r"\top"),
        Or(items) => junction_latex(items, presburger_latex, r" \lor ", r"\bot"),
        Implies(left, right) => {
            implication_latex(&presburger_latex(left), &presburger_latex(right))
        }
        Exists(variable, body) => {
            quantifier_latex(r"\exists", variable.name(), &presburger_latex(body))
        }
        ForAll(variable, body) => {
            quantifier_latex(r"\forall", variable.name(), &presburger_latex(body))
        }
    }
}

fn acf_latex(formula: &AcfFormula) -> String {
    use AcfFormula::*;

    match formula {
        True => r"\top".into(),
        False => r"\bot".into(),
        Eq(polynomial) => format!("{} = 0", latex(&polynomial.to_expr())),
        Ne(polynomial) => format!(r"{} \ne 0", latex(&polynomial.to_expr())),
        Not(body) => format!(r"\neg\left({}\right)", acf_latex(body)),
        And(items) => junction_latex(items, acf_latex, r" \land ", r"\top"),
        Or(items) => junction_latex(items, acf_latex, r" \lor ", r"\bot"),
        Implies(left, right) => implication_latex(&acf_latex(left), &acf_latex(right)),
        Exists(variable, body) => quantifier_latex(r"\exists", variable.name(), &acf_latex(body)),
        ForAll(variable, body) => quantifier_latex(r"\forall", variable.name(), &acf_latex(body)),
    }
}

fn qbf_latex(formula: &QbfFormula) -> String {
    use QbfFormula::*;

    match formula {
        Matrix(expression) => PyBoolExpr::latex_body(expression),
        Not(body) => format!(r"\neg\left({}\right)", qbf_latex(body)),
        And(items) => junction_latex(items, qbf_latex, r" \land ", r"\top"),
        Or(items) => junction_latex(items, qbf_latex, r" \lor ", r"\bot"),
        Exists(variable, body) => quantifier_latex(r"\exists", variable, &qbf_latex(body)),
        ForAll(variable, body) => quantifier_latex(r"\forall", variable, &qbf_latex(body)),
    }
}

fn linear_term_latex(term: &LinearTerm) -> String {
    let constant = Expr::integer(term.constant_part().clone());
    let variables = term.coefficients().map(|(variable, coefficient)| {
        Expr::mul([Expr::integer(coefficient.clone()), Expr::from(variable)])
    });
    latex(&Expr::add(std::iter::once(constant).chain(variables)))
}

fn junction_latex<T>(
    items: &[T],
    render: fn(&T) -> String,
    connective: &str,
    identity: &str,
) -> String {
    match items {
        [] => identity.to_owned(),
        [only] => render(only),
        _ => format!(
            r"\left({}\right)",
            items
                .iter()
                .map(render)
                .collect::<Vec<_>>()
                .join(connective)
        ),
    }
}

fn implication_latex(left: &str, right: &str) -> String {
    format!(r"\left({left} \to {right}\right)")
}

fn quantifier_latex(quantifier: &str, variable: &str, body: &str) -> String {
    format!(
        r"\left({quantifier} {}.\;{body}\right)",
        symbol_latex(variable)
    )
}
