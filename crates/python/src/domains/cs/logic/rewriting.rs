//! Python interface to first-order terms, exact unification, reduction orders,
//! and bounded Knuth–Bendix completion.

use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use symrs_logic::rewriting::{
    CompletionOutcome, Confluence, CriticalPair, ReductionOrder, Rule, Term, UnificationError,
    check_confluence, check_confluence_assuming_termination, complete, critical_pairs, match_term,
    normalize, positions, replace_at, rewrite_at, substitute, unify,
};

use super::{PyLogicLimits, limits as logic_limits, logic_error};
use crate::core::latex::{inline_math, symbol_latex};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyTerm>()?;
    module.add_class::<PyRule>()?;
    module.add_class::<PyReductionOrder>()?;
    module.add_class::<PyCriticalPair>()?;
    module.add_class::<PyConfluence>()?;
    module.add_class::<PyCompletionOutcome>()?;
    module.add_function(wrap_pyfunction!(py_positions, module)?)?;
    module.add_function(wrap_pyfunction!(py_replace_at, module)?)?;
    module.add_function(wrap_pyfunction!(py_substitute, module)?)?;
    module.add_function(wrap_pyfunction!(py_match_term, module)?)?;
    module.add_function(wrap_pyfunction!(py_unify, module)?)?;
    module.add_function(wrap_pyfunction!(py_rewrite_at, module)?)?;
    module.add_function(wrap_pyfunction!(py_normalize, module)?)?;
    module.add_function(wrap_pyfunction!(py_critical_pairs, module)?)?;
    module.add_function(wrap_pyfunction!(py_check_confluence, module)?)?;
    module.add_function(wrap_pyfunction!(
        py_check_confluence_assuming_termination,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(py_complete, module)?)
}

/// An immutable first-order term over named variables and ranked applications.
///
/// A constant is an application with no arguments. Equality is structural.
#[pyclass(
    frozen,
    from_py_object,
    eq,
    hash,
    name = "Term",
    module = "symrs.logic.rewriting"
)]
#[derive(Clone, PartialEq, Eq)]
struct PyTerm(Term);

#[pymethods]
impl PyTerm {
    /// Constructs a variable.
    #[staticmethod]
    fn var(name: String) -> Self {
        Self(Term::Var(name))
    }

    /// Constructs a constant, which is an application with no arguments.
    #[staticmethod]
    fn constant(name: String) -> Self {
        Self(Term::App(name, Vec::new()))
    }

    /// Constructs an application of `symbol` to `args`, in argument order.
    #[staticmethod]
    fn app(symbol: String, args: Vec<PyTerm>) -> Self {
        Self(Term::App(
            symbol,
            args.into_iter().map(|argument| argument.0).collect(),
        ))
    }

    /// Returns "var" for a variable and "app" for an application.
    #[getter]
    fn kind(&self) -> &'static str {
        match &self.0 {
            Term::Var(_) => "var",
            Term::App(_, _) => "app",
        }
    }

    /// Returns the variable name, or the head symbol of an application.
    #[getter]
    fn name(&self) -> &str {
        match &self.0 {
            Term::Var(name) | Term::App(name, _) => name,
        }
    }

    /// Returns the arguments in order; a variable has no arguments.
    #[getter]
    fn args(&self) -> Vec<PyTerm> {
        match &self.0 {
            Term::Var(_) => Vec::new(),
            Term::App(_, args) => args.iter().cloned().map(Self).collect(),
        }
    }

    /// Returns the subterm at a zero-based child-index position.
    ///
    /// The empty position is the whole term. Returns None for an invalid path.
    fn subterm(&self, position: Vec<usize>) -> Option<Self> {
        self.0.subterm(&position).cloned().map(Self)
    }

    fn __repr__(&self) -> String {
        format!("Term({:?})", self.0)
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&term_latex(&self.0))
    }
}

impl Hash for PyTerm {
    fn hash<H: Hasher>(&self, state: &mut H) {
        hash_term(&self.0, state);
    }
}

/// A rewrite rule with a nonvariable left side and no extra right-side variables.
#[pyclass(
    frozen,
    from_py_object,
    eq,
    hash,
    name = "Rule",
    module = "symrs.logic.rewriting"
)]
#[derive(Clone, PartialEq, Eq)]
struct PyRule(Rule);

#[pymethods]
impl PyRule {
    /// Constructs a rule and checks its variable discipline and ranked signature.
    #[new]
    #[pyo3(signature = (lhs, rhs, limits=None))]
    fn new(
        py: Python<'_>,
        lhs: &PyTerm,
        rhs: &PyTerm,
        limits: Option<&PyLogicLimits>,
    ) -> PyResult<Self> {
        let lhs = lhs.0.clone();
        let rhs = rhs.0.clone();
        let limits = logic_limits(limits);
        py.detach(move || Rule::new(&lhs, &rhs, &limits))
            .map(Self)
            .map_err(logic_error)
    }

    #[getter]
    fn lhs(&self) -> PyTerm {
        PyTerm(self.0.lhs().clone())
    }

    #[getter]
    fn rhs(&self) -> PyTerm {
        PyTerm(self.0.rhs().clone())
    }

    fn __repr__(&self) -> String {
        format!("Rule({:?} -> {:?})", self.0.lhs(), self.0.rhs())
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"{} \to {}",
            term_latex(self.0.lhs()),
            term_latex(self.0.rhs())
        ))
    }
}

impl Hash for PyRule {
    fn hash<H: Hasher>(&self, state: &mut H) {
        hash_term(self.0.lhs(), state);
        hash_term(self.0.rhs(), state);
    }
}

/// A strict LPO or KBO reduction order over an explicit symbol precedence.
#[pyclass(frozen, name = "ReductionOrder", module = "symrs.logic.rewriting")]
struct PyReductionOrder {
    order: ReductionOrder,
    kind: &'static str,
}

#[pymethods]
impl PyReductionOrder {
    /// Constructs the lexicographic path order; the precedence lists symbols greatest first.
    #[staticmethod]
    #[pyo3(signature = (precedence, limits=None))]
    fn lpo(
        py: Python<'_>,
        precedence: Vec<String>,
        limits: Option<&PyLogicLimits>,
    ) -> PyResult<Self> {
        let limits = logic_limits(limits);
        py.detach(move || {
            let precedence = precedence.iter().map(String::as_str).collect::<Vec<_>>();
            ReductionOrder::lpo(&precedence, &limits)
        })
        .map(|order| Self { order, kind: "lpo" })
        .map_err(logic_error)
    }

    /// Constructs the Knuth–Bendix order from `(symbol, weight)` entries in decreasing
    /// precedence. Every variable has the same positive `variable_weight`.
    #[staticmethod]
    #[pyo3(signature = (variable_weight, precedence, limits=None))]
    fn kbo(
        py: Python<'_>,
        variable_weight: u64,
        precedence: Vec<(String, u64)>,
        limits: Option<&PyLogicLimits>,
    ) -> PyResult<Self> {
        let limits = logic_limits(limits);
        py.detach(move || {
            let precedence = precedence
                .iter()
                .map(|(symbol, weight)| (symbol.as_str(), *weight))
                .collect::<Vec<_>>();
            ReductionOrder::kbo(variable_weight, &precedence, &limits)
        })
        .map(|order| Self { order, kind: "kbo" })
        .map_err(logic_error)
    }

    /// Returns whether `left` is strictly greater than `right`.
    ///
    /// False covers equality, the reverse ordering, and incomparability.
    #[pyo3(signature = (left, right, limits=None))]
    fn greater(
        &self,
        py: Python<'_>,
        left: &PyTerm,
        right: &PyTerm,
        limits: Option<&PyLogicLimits>,
    ) -> PyResult<bool> {
        let limits = logic_limits(limits);
        py.detach(|| self.order.greater(&left.0, &right.0, &limits))
            .map_err(logic_error)
    }

    /// Checks whether every rule strictly decreases, certifying termination.
    #[pyo3(signature = (rules, limits=None))]
    fn certifies_termination(
        &self,
        py: Python<'_>,
        rules: Vec<PyRule>,
        limits: Option<&PyLogicLimits>,
    ) -> PyResult<bool> {
        let rules = rules.into_iter().map(|rule| rule.0).collect::<Vec<_>>();
        let limits = logic_limits(limits);
        py.detach(|| self.order.certifies_termination(&rules, &limits))
            .map_err(logic_error)
    }

    fn __repr__(&self) -> String {
        format!("ReductionOrder({})", self.kind)
    }
}

/// One critical peak between two rules; rule indices are zero-based.
#[pyclass(frozen, name = "CriticalPair", module = "symrs.logic.rewriting")]
struct PyCriticalPair(CriticalPair);

#[pymethods]
impl PyCriticalPair {
    /// Index of the rule reduced at the root of the outer term.
    #[getter]
    fn outer_rule(&self) -> usize {
        self.0.outer_rule
    }

    /// Index of the rule reduced at the inner position.
    #[getter]
    fn inner_rule(&self) -> usize {
        self.0.inner_rule
    }

    /// Position of the inner redex in the outer left side.
    #[getter]
    fn position(&self) -> Vec<usize> {
        self.0.position.clone()
    }

    /// Outer reduct.
    #[getter]
    fn left(&self) -> PyTerm {
        PyTerm(self.0.left.clone())
    }

    /// Inner reduct.
    #[getter]
    fn right(&self) -> PyTerm {
        PyTerm(self.0.right.clone())
    }

    fn __repr__(&self) -> String {
        format!(
            "CriticalPair(outer_rule={}, inner_rule={}, position={:?})",
            self.0.outer_rule, self.0.inner_rule, self.0.position
        )
    }
}

/// An exact confluence verdict on a terminating rewrite system.
#[pyclass(frozen, name = "Confluence", module = "symrs.logic.rewriting")]
struct PyConfluence {
    kind: &'static str,
    pair: Option<CriticalPair>,
    left_normal_form: Option<Term>,
    right_normal_form: Option<Term>,
}

impl PyConfluence {
    fn from_verdict(verdict: Confluence) -> Self {
        match verdict {
            Confluence::Confluent => Self {
                kind: "confluent",
                pair: None,
                left_normal_form: None,
                right_normal_form: None,
            },
            Confluence::NonConfluent {
                pair,
                left_normal_form,
                right_normal_form,
            } => Self {
                kind: "non_confluent",
                pair: Some(*pair),
                left_normal_form: Some(left_normal_form),
                right_normal_form: Some(right_normal_form),
            },
            verdict => unreachable!("unknown confluence verdict: {verdict:?}"),
        }
    }
}

#[pymethods]
impl PyConfluence {
    /// Returns "confluent" or "non_confluent".
    #[getter]
    fn kind(&self) -> &'static str {
        self.kind
    }

    /// Returns whether every critical pair is joinable.
    #[getter]
    fn is_confluent(&self) -> bool {
        self.kind == "confluent"
    }

    /// The witnessing critical pair, or None when confluent.
    #[getter]
    fn pair(&self) -> Option<PyCriticalPair> {
        self.pair.clone().map(PyCriticalPair)
    }

    /// Normal form of the left reduct of the witness, or None when confluent.
    #[getter]
    fn left_normal_form(&self) -> Option<PyTerm> {
        self.left_normal_form.clone().map(PyTerm)
    }

    /// Normal form of the right reduct of the witness, or None when confluent.
    #[getter]
    fn right_normal_form(&self) -> Option<PyTerm> {
        self.right_normal_form.clone().map(PyTerm)
    }

    fn __repr__(&self) -> String {
        format!("Confluence({})", self.kind)
    }
}

/// The result of bounded Knuth–Bendix completion.
#[pyclass(frozen, name = "CompletionOutcome", module = "symrs.logic.rewriting")]
struct PyCompletionOutcome {
    kind: &'static str,
    rules: Option<Vec<Rule>>,
    left: Option<Term>,
    right: Option<Term>,
}

impl PyCompletionOutcome {
    fn from_outcome(outcome: CompletionOutcome) -> Self {
        match outcome {
            CompletionOutcome::Convergent(rules) => Self {
                kind: "convergent",
                rules: Some(rules),
                left: None,
                right: None,
            },
            CompletionOutcome::Unorientable { left, right } => Self {
                kind: "unorientable",
                rules: None,
                left: Some(left),
                right: Some(right),
            },
            outcome => unreachable!("unknown completion outcome: {outcome:?}"),
        }
    }
}

#[pymethods]
impl PyCompletionOutcome {
    /// Returns "convergent" or "unorientable".
    #[getter]
    fn kind(&self) -> &'static str {
        self.kind
    }

    /// Returns whether completion produced a certified convergent system.
    #[getter]
    fn is_convergent(&self) -> bool {
        self.kind == "convergent"
    }

    /// The interreduced rule system, or None when an equation is unorientable.
    #[getter]
    fn rules(&self) -> Option<Vec<PyRule>> {
        self.rules
            .as_ref()
            .map(|rules| rules.iter().cloned().map(PyRule).collect())
    }

    /// Normal form of the left side of an unorientable equation, or None when convergent.
    #[getter]
    fn left(&self) -> Option<PyTerm> {
        self.left.clone().map(PyTerm)
    }

    /// Normal form of the right side of an unorientable equation, or None when convergent.
    #[getter]
    fn right(&self) -> Option<PyTerm> {
        self.right.clone().map(PyTerm)
    }

    fn __repr__(&self) -> String {
        match &self.rules {
            Some(rules) => format!("CompletionOutcome(convergent, {} rules)", rules.len()),
            None => "CompletionOutcome(unorientable)".to_owned(),
        }
    }
}

/// Lists every subterm position, including variables, in left-to-right preorder.
#[pyfunction(name = "positions")]
#[pyo3(signature = (term, limits=None))]
fn py_positions(
    py: Python<'_>,
    term: &PyTerm,
    limits: Option<&PyLogicLimits>,
) -> PyResult<Vec<Vec<usize>>> {
    let term = term.0.clone();
    let limits = logic_limits(limits);
    py.detach(move || positions(&term, &limits))
        .map_err(logic_error)
}

/// Replaces the subterm at `position`; raises ValueError for an invalid path.
#[pyfunction(name = "replace_at")]
#[pyo3(signature = (term, position, replacement, limits=None))]
fn py_replace_at(
    py: Python<'_>,
    term: &PyTerm,
    position: Vec<usize>,
    replacement: &PyTerm,
    limits: Option<&PyLogicLimits>,
) -> PyResult<PyTerm> {
    let term = term.0.clone();
    let replacement = replacement.0.clone();
    let limits = logic_limits(limits);
    py.detach(move || replace_at(&term, &position, &replacement, &limits))
        .map(PyTerm)
        .map_err(logic_error)
}

/// Applies a simultaneous substitution without substituting inside its images.
#[pyfunction(name = "substitute")]
#[pyo3(signature = (term, substitution, limits=None))]
fn py_substitute(
    py: Python<'_>,
    term: &PyTerm,
    substitution: BTreeMap<String, PyTerm>,
    limits: Option<&PyLogicLimits>,
) -> PyResult<PyTerm> {
    let term = term.0.clone();
    let substitution = substitution
        .into_iter()
        .map(|(name, value)| (name, value.0))
        .collect::<BTreeMap<_, _>>();
    let limits = logic_limits(limits);
    py.detach(move || substitute(&term, &substitution, &limits))
        .map(PyTerm)
        .map_err(logic_error)
}

/// Matches `pattern` to `subject` by binding variables only in the pattern.
///
/// Returns None when no match exists; subject variables are rigid and repeated
/// pattern variables must agree.
#[pyfunction(name = "match_term")]
#[pyo3(signature = (pattern, subject, limits=None))]
fn py_match_term(
    py: Python<'_>,
    pattern: &PyTerm,
    subject: &PyTerm,
    limits: Option<&PyLogicLimits>,
) -> PyResult<Option<BTreeMap<String, PyTerm>>> {
    let pattern = pattern.0.clone();
    let subject = subject.0.clone();
    let limits = logic_limits(limits);
    py.detach(move || match_term(&pattern, &subject, &limits))
        .map(|bindings| bindings.map(py_bindings))
        .map_err(logic_error)
}

/// Computes an idempotent most-general unifier of two terms.
///
/// Variables of the same name are shared between the terms. Raises ValueError
/// for an occurs-check failure or a symbol/arity conflict, and for a limit error.
#[pyfunction(name = "unify")]
#[pyo3(signature = (left, right, limits=None))]
fn py_unify(
    py: Python<'_>,
    left: &PyTerm,
    right: &PyTerm,
    limits: Option<&PyLogicLimits>,
) -> PyResult<BTreeMap<String, PyTerm>> {
    let left = left.0.clone();
    let right = right.0.clone();
    let limits = logic_limits(limits);
    py.detach(move || unify(&left, &right, &limits))
        .map(py_bindings)
        .map_err(unification_error)
}

/// Applies one rule at `position`; returns None where the rule does not match.
///
/// Raises ValueError for an invalid position.
#[pyfunction(name = "rewrite_at")]
#[pyo3(signature = (term, position, rule, limits=None))]
fn py_rewrite_at(
    py: Python<'_>,
    term: &PyTerm,
    position: Vec<usize>,
    rule: &PyRule,
    limits: Option<&PyLogicLimits>,
) -> PyResult<Option<PyTerm>> {
    let term = term.0.clone();
    let rule = rule.0.clone();
    let limits = logic_limits(limits);
    py.detach(move || rewrite_at(&term, &position, &rule, &limits))
        .map(|result| result.map(PyTerm))
        .map_err(logic_error)
}

/// Reduces by leftmost-outermost position and then rule order to a normal form.
///
/// Raises ValueError rather than returning a partial normal form when a limit
/// is exhausted.
#[pyfunction(name = "normalize")]
#[pyo3(signature = (term, rules, limits=None))]
fn py_normalize(
    py: Python<'_>,
    term: &PyTerm,
    rules: Vec<PyRule>,
    limits: Option<&PyLogicLimits>,
) -> PyResult<PyTerm> {
    let term = term.0.clone();
    let rules = rules.into_iter().map(|rule| rule.0).collect::<Vec<_>>();
    let limits = logic_limits(limits);
    py.detach(move || normalize(&term, &rules, &limits))
        .map(PyTerm)
        .map_err(logic_error)
}

/// Enumerates all ordered nonvariable overlaps with rule copies renamed apart.
#[pyfunction(name = "critical_pairs")]
#[pyo3(signature = (rules, limits=None))]
fn py_critical_pairs(
    py: Python<'_>,
    rules: Vec<PyRule>,
    limits: Option<&PyLogicLimits>,
) -> PyResult<Vec<PyCriticalPair>> {
    let rules = rules.into_iter().map(|rule| rule.0).collect::<Vec<_>>();
    let limits = logic_limits(limits);
    py.detach(move || critical_pairs(&rules, &limits))
        .map(|pairs| pairs.into_iter().map(PyCriticalPair).collect())
        .map_err(logic_error)
}

/// Checks confluence after certifying that every rule decreases under `order`.
///
/// A failure to establish termination raises ValueError; it is not nonconfluence.
#[pyfunction(name = "check_confluence")]
#[pyo3(signature = (rules, order, limits=None))]
fn py_check_confluence(
    py: Python<'_>,
    rules: Vec<PyRule>,
    order: &PyReductionOrder,
    limits: Option<&PyLogicLimits>,
) -> PyResult<PyConfluence> {
    let rules = rules.into_iter().map(|rule| rule.0).collect::<Vec<_>>();
    let order = order.order.clone();
    let limits = logic_limits(limits);
    py.detach(move || check_confluence(&rules, &order, &limits))
        .map(PyConfluence::from_verdict)
        .map_err(logic_error)
}

/// Checks confluence under the caller's premise that `rules` terminate.
#[pyfunction(name = "check_confluence_assuming_termination")]
#[pyo3(signature = (rules, limits=None))]
fn py_check_confluence_assuming_termination(
    py: Python<'_>,
    rules: Vec<PyRule>,
    limits: Option<&PyLogicLimits>,
) -> PyResult<PyConfluence> {
    let rules = rules.into_iter().map(|rule| rule.0).collect::<Vec<_>>();
    let limits = logic_limits(limits);
    py.detach(move || check_confluence_assuming_termination(&rules, &limits))
        .map(PyConfluence::from_verdict)
        .map_err(logic_error)
}

/// Attempts deterministic Knuth–Bendix completion of equations under `order`.
///
/// Returns an unorientable outcome when the selected order cannot orient a
/// remaining equation; this does not rule out another completion strategy.
#[pyfunction(name = "complete")]
#[pyo3(signature = (equations, order, limits=None))]
fn py_complete(
    py: Python<'_>,
    equations: Vec<(PyTerm, PyTerm)>,
    order: &PyReductionOrder,
    limits: Option<&PyLogicLimits>,
) -> PyResult<PyCompletionOutcome> {
    let equations = equations
        .into_iter()
        .map(|(left, right)| (left.0, right.0))
        .collect::<Vec<_>>();
    let order = order.order.clone();
    let limits = logic_limits(limits);
    py.detach(move || complete(&equations, &order, &limits))
        .map(PyCompletionOutcome::from_outcome)
        .map_err(logic_error)
}

fn hash_term<H: Hasher>(term: &Term, state: &mut H) {
    match term {
        Term::Var(name) => {
            0u8.hash(state);
            name.hash(state);
        }
        Term::App(name, args) => {
            1u8.hash(state);
            name.hash(state);
            args.len().hash(state);
            for argument in args {
                hash_term(argument, state);
            }
        }
    }
}

fn py_bindings(bindings: BTreeMap<String, Term>) -> BTreeMap<String, PyTerm> {
    bindings
        .into_iter()
        .map(|(name, term)| (name, PyTerm(term)))
        .collect()
}

fn unification_error(error: UnificationError) -> PyErr {
    match error {
        UnificationError::Logic(error) => logic_error(error),
        error => PyValueError::new_err(error.to_string()),
    }
}

fn term_latex(term: &Term) -> String {
    match term {
        Term::Var(name) => symbol_latex(name),
        Term::App(symbol, args) => {
            let symbol = format!(r"\mathsf{{{}}}", symbol_latex(symbol));
            if args.is_empty() {
                symbol
            } else {
                let args = args.iter().map(term_latex).collect::<Vec<_>>().join(", ");
                format!(r"{symbol}\left({args}\right)")
            }
        }
    }
}
