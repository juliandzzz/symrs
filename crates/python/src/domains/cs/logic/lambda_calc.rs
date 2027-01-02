//! Named λ-terms, SKI combinators, Church encodings, Hindley–Milner
//! inference, and explicitly typed proof terms.

use std::collections::BTreeMap;

use pyo3::prelude::*;
use symrs_logic::lambda_calc as native;
use symrs_logic::{LogicError, LogicLimits};

use super::PyLogicLimits;
use crate::core::latex::{inline_math, symbol_latex};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyLambdaTerm>()?;
    module.add_class::<PySkiTerm>()?;
    module.add_class::<PyLambdaStrategy>()?;
    module.add_class::<PyLambdaRules>()?;
    module.add_class::<PyLambdaRule>()?;
    module.add_class::<PyLambdaBranch>()?;
    module.add_class::<PyLambdaStep>()?;
    module.add_class::<PyJoinability>()?;
    module.add_class::<PyHmExpr>()?;
    module.add_class::<PyTypeVariable>()?;
    module.add_class::<PyHmType>()?;
    module.add_class::<PyScheme>()?;
    module.add_class::<PyConstraintReason>()?;
    module.add_class::<PyTypeConstraint>()?;
    module.add_class::<PyHmSubstitution>()?;
    module.add_class::<PyHmInference>()?;
    module.add_class::<PyStlcType>()?;
    module.add_class::<PyStlcTerm>()?;
    module.add_function(wrap_pyfunction!(substitute, module)?)?;
    module.add_function(wrap_pyfunction!(alpha_equivalent, module)?)?;
    module.add_function(wrap_pyfunction!(reduce_once, module)?)?;
    module.add_function(wrap_pyfunction!(normalize, module)?)?;
    module.add_function(wrap_pyfunction!(reduce_trace, module)?)?;
    module.add_function(wrap_pyfunction!(joinability, module)?)?;
    module.add_function(wrap_pyfunction!(church_bool, module)?)?;
    module.add_function(wrap_pyfunction!(church_numeral, module)?)?;
    module.add_function(wrap_pyfunction!(as_church_bool, module)?)?;
    module.add_function(wrap_pyfunction!(as_church_numeral, module)?)?;
    module.add_function(wrap_pyfunction!(bracket_abstract, module)?)?;
    module.add_function(wrap_pyfunction!(to_ski, module)?)?;
    module.add_function(wrap_pyfunction!(from_ski, module)?)?;
    module.add_function(wrap_pyfunction!(reduce_ski_once, module)?)?;
    module.add_function(wrap_pyfunction!(normalize_ski, module)?)?;
    module.add_function(wrap_pyfunction!(infer_hm, module)?)?;
    module.add_function(wrap_pyfunction!(stlc_type, module)?)?;
    module.add_function(wrap_pyfunction!(check_stlc, module)?)
}

/// A named untyped λ-term. Cloning shares immutable syntax.
#[pyclass(frozen, eq, name = "LambdaTerm", module = "symrs.logic.lambda_calc")]
#[derive(Clone, PartialEq, Eq)]
struct PyLambdaTerm(native::LambdaTerm);

#[pymethods]
impl PyLambdaTerm {
    /// Constructs a variable, free unless bound by an enclosing abstraction.
    #[staticmethod]
    fn var(name: String) -> Self {
        Self(native::LambdaTerm::var(name))
    }

    /// Binds free occurrences of `parameter` in `body`.
    #[staticmethod]
    #[pyo3(signature = (parameter, body, limits=None))]
    fn abs(
        py: Python<'_>,
        parameter: String,
        body: &Self,
        limits: Option<&PyLogicLimits>,
    ) -> PyResult<Self> {
        let body = body.0.clone();
        with_limits(py, limits, move |limits| {
            native::LambdaTerm::abs(parameter, body, limits)
        })
        .map(Self)
    }

    /// Applies `function` to `argument`.
    #[staticmethod]
    #[pyo3(signature = (function, argument, limits=None))]
    fn app(
        py: Python<'_>,
        function: &Self,
        argument: &Self,
        limits: Option<&PyLogicLimits>,
    ) -> PyResult<Self> {
        let function = function.0.clone();
        let argument = argument.0.clone();
        with_limits(py, limits, move |limits| {
            native::LambdaTerm::app(function, argument, limits)
        })
        .map(Self)
    }

    /// The node kind: ``var``, ``abs``, or ``app``.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.0.view() {
            native::LambdaView::Var(_) => "var",
            native::LambdaView::Abs(..) => "abs",
            native::LambdaView::App(..) => "app",
        }
    }

    /// The variable name, or None for a non-variable node.
    #[getter]
    fn name(&self) -> Option<String> {
        match self.0.view() {
            native::LambdaView::Var(name) => Some(name.to_owned()),
            _ => None,
        }
    }

    /// The binder of an abstraction, or None.
    #[getter]
    fn parameter(&self) -> Option<String> {
        match self.0.view() {
            native::LambdaView::Abs(parameter, _) => Some(parameter.to_owned()),
            _ => None,
        }
    }

    /// The body of an abstraction, or None.
    #[getter]
    fn body(&self) -> Option<Self> {
        match self.0.view() {
            native::LambdaView::Abs(_, body) => Some(Self(body.clone())),
            _ => None,
        }
    }

    /// The function of an application, or None.
    #[getter]
    fn function(&self) -> Option<Self> {
        match self.0.view() {
            native::LambdaView::App(function, _) => Some(Self(function.clone())),
            _ => None,
        }
    }

    /// The argument of an application, or None.
    #[getter]
    fn argument(&self) -> Option<Self> {
        match self.0.view() {
            native::LambdaView::App(_, argument) => Some(Self(argument.clone())),
            _ => None,
        }
    }

    fn __repr__(&self) -> String {
        render_lambda(&self.0, 0, 0)
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&lambda_latex(&self.0))
    }
}

/// An open or closed expression over the S, K, and I combinators.
#[pyclass(frozen, eq, name = "SkiTerm", module = "symrs.logic.lambda_calc")]
#[derive(Clone, PartialEq, Eq)]
struct PySkiTerm(native::SkiTerm);

#[pymethods]
impl PySkiTerm {
    #[staticmethod]
    fn s() -> Self {
        Self(native::SkiTerm::s())
    }

    #[staticmethod]
    fn k() -> Self {
        Self(native::SkiTerm::k())
    }

    #[staticmethod]
    fn i() -> Self {
        Self(native::SkiTerm::i())
    }

    /// Constructs a free or bound combinator variable.
    #[staticmethod]
    fn var(name: String) -> Self {
        Self(native::SkiTerm::var(name))
    }

    /// Applies `function` to `argument`.
    #[staticmethod]
    #[pyo3(signature = (function, argument, limits=None))]
    fn app(
        py: Python<'_>,
        function: &Self,
        argument: &Self,
        limits: Option<&PyLogicLimits>,
    ) -> PyResult<Self> {
        let function = function.0.clone();
        let argument = argument.0.clone();
        with_limits(py, limits, move |limits| {
            native::SkiTerm::app(function, argument, limits)
        })
        .map(Self)
    }

    /// The node kind: ``s``, ``k``, ``i``, ``var``, or ``app``.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.0.view() {
            native::SkiView::S => "s",
            native::SkiView::K => "k",
            native::SkiView::I => "i",
            native::SkiView::Var(_) => "var",
            native::SkiView::App(..) => "app",
        }
    }

    /// The variable name, or None for a combinator or application.
    #[getter]
    fn name(&self) -> Option<String> {
        match self.0.view() {
            native::SkiView::Var(name) => Some(name.to_owned()),
            _ => None,
        }
    }

    /// The function of an application, or None.
    #[getter]
    fn function(&self) -> Option<Self> {
        match self.0.view() {
            native::SkiView::App(function, _) => Some(Self(function.clone())),
            _ => None,
        }
    }

    /// The argument of an application, or None.
    #[getter]
    fn argument(&self) -> Option<Self> {
        match self.0.view() {
            native::SkiView::App(_, argument) => Some(Self(argument.clone())),
            _ => None,
        }
    }

    fn __repr__(&self) -> String {
        render_ski(&self.0, 0, 0)
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&ski_latex(&self.0))
    }
}

/// Which redex to contract when more than one is present.
#[pyclass(
    frozen,
    eq,
    from_py_object,
    name = "LambdaStrategy",
    module = "symrs.logic.lambda_calc"
)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum PyLambdaStrategy {
    NormalOrder,
    CallByValue,
}

/// Which contextual λ-rules are available.
#[pyclass(
    frozen,
    eq,
    from_py_object,
    name = "LambdaRules",
    module = "symrs.logic.lambda_calc"
)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum PyLambdaRules {
    Beta,
    BetaEta,
}

/// The rule used by one contraction.
#[pyclass(frozen, eq, name = "LambdaRule", module = "symrs.logic.lambda_calc")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum PyLambdaRule {
    Beta,
    Eta,
}

/// One edge on a path to a redex, read from the term root.
#[pyclass(frozen, eq, name = "LambdaBranch", module = "symrs.logic.lambda_calc")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum PyLambdaBranch {
    Body,
    Function,
    Argument,
}

/// The rule, path, and result of one exact contraction.
#[pyclass(frozen, eq, name = "LambdaStep", module = "symrs.logic.lambda_calc")]
#[derive(Clone, PartialEq, Eq)]
struct PyLambdaStep(native::LambdaStep);

#[pymethods]
impl PyLambdaStep {
    #[getter]
    fn rule(&self) -> PyLambdaRule {
        self.0.rule.into()
    }

    /// The path from the source root to the contracted redex.
    #[getter]
    fn position(&self) -> Vec<PyLambdaBranch> {
        self.0
            .position
            .iter()
            .copied()
            .map(PyLambdaBranch::from)
            .collect()
    }

    #[getter]
    fn result(&self) -> PyLambdaTerm {
        PyLambdaTerm(self.0.result.clone())
    }

    fn __repr__(&self) -> String {
        let position: Vec<&str> = self.0.position.iter().copied().map(branch_name).collect();
        format!(
            "LambdaStep(rule={}, position={position:?}, result={})",
            rule_name(self.0.rule),
            render_lambda(&self.0.result, 0, 0)
        )
    }
}

/// A bounded common-reduct search report.
///
/// ``is_joined == False`` means no witness was found within the contraction
/// bound, not that the terms are nonjoinable.
#[pyclass(frozen, eq, name = "Joinability", module = "symrs.logic.lambda_calc")]
#[derive(Clone, PartialEq, Eq)]
struct PyJoinability(native::Joinability);

#[pymethods]
impl PyJoinability {
    #[getter]
    fn is_joined(&self) -> bool {
        matches!(&self.0, native::Joinability::Joined { .. })
    }

    #[getter]
    fn common_reduct(&self) -> Option<PyLambdaTerm> {
        match &self.0 {
            native::Joinability::Joined { common_reduct, .. } => {
                Some(PyLambdaTerm(common_reduct.clone()))
            }
            native::Joinability::NotFoundWithinBound => None,
        }
    }

    /// Contractions from the left input to the witness.
    #[getter]
    fn left(&self) -> Vec<PyLambdaStep> {
        match &self.0 {
            native::Joinability::Joined { left, .. } => {
                left.iter().cloned().map(PyLambdaStep).collect()
            }
            native::Joinability::NotFoundWithinBound => Vec::new(),
        }
    }

    /// Contractions from the right input to the witness.
    #[getter]
    fn right(&self) -> Vec<PyLambdaStep> {
        match &self.0 {
            native::Joinability::Joined { right, .. } => {
                right.iter().cloned().map(PyLambdaStep).collect()
            }
            native::Joinability::NotFoundWithinBound => Vec::new(),
        }
    }

    fn __repr__(&self) -> String {
        match &self.0 {
            native::Joinability::Joined { common_reduct, .. } => format!(
                "Joinability(joined, common_reduct={})",
                render_lambda(common_reduct, 0, 0)
            ),
            native::Joinability::NotFoundWithinBound => {
                "Joinability(not_found_within_bound)".to_owned()
            }
        }
    }
}

/// An unannotated expression of the nonrecursive Hindley–Milner language.
#[pyclass(frozen, eq, name = "HmExpr", module = "symrs.logic.lambda_calc")]
#[derive(Clone, PartialEq, Eq)]
struct PyHmExpr(native::HmExpr);

#[pymethods]
impl PyHmExpr {
    #[staticmethod]
    fn var(name: String) -> Self {
        Self(native::HmExpr::Var(name))
    }

    #[staticmethod]
    fn lambda_(parameter: String, body: &Self) -> Self {
        Self(native::HmExpr::Lambda {
            parameter,
            body: Box::new(body.0.clone()),
        })
    }

    #[staticmethod]
    fn apply(function: &Self, argument: &Self) -> Self {
        Self(native::HmExpr::Apply(
            Box::new(function.0.clone()),
            Box::new(argument.0.clone()),
        ))
    }

    /// Binds `name` to `value` in `body`; the binding is generalized.
    #[staticmethod]
    #[pyo3(name = "let")]
    fn let_(name: String, value: &Self, body: &Self) -> Self {
        Self(native::HmExpr::Let {
            name,
            value: Box::new(value.0.clone()),
            body: Box::new(body.0.clone()),
        })
    }

    #[staticmethod]
    fn boolean(value: bool) -> Self {
        Self(native::HmExpr::Bool(value))
    }

    #[staticmethod]
    fn integer(value: i64) -> Self {
        Self(native::HmExpr::Int(value))
    }

    #[staticmethod]
    fn if_(condition: &Self, then_branch: &Self, else_branch: &Self) -> Self {
        Self(native::HmExpr::If {
            condition: Box::new(condition.0.clone()),
            then_branch: Box::new(then_branch.0.clone()),
            else_branch: Box::new(else_branch.0.clone()),
        })
    }

    /// The node kind.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.0 {
            native::HmExpr::Var(_) => "var",
            native::HmExpr::Lambda { .. } => "lambda",
            native::HmExpr::Apply(..) => "apply",
            native::HmExpr::Let { .. } => "let",
            native::HmExpr::Bool(_) => "bool",
            native::HmExpr::Int(_) => "int",
            native::HmExpr::If { .. } => "if",
        }
    }
}

/// A Hindley–Milner type-variable identifier.
#[pyclass(
    frozen,
    eq,
    from_py_object,
    name = "TypeVariable",
    module = "symrs.logic.lambda_calc"
)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct PyTypeVariable(native::TypeVariable);

#[pymethods]
impl PyTypeVariable {
    #[new]
    fn new(id: u64) -> Self {
        Self(native::TypeVariable(id))
    }

    #[getter]
    fn id(&self) -> u64 {
        self.0.0
    }

    fn __repr__(&self) -> String {
        format!("TypeVariable({})", self.0.0)
    }
}

/// A monotype with variables representing unknowns.
#[pyclass(frozen, eq, name = "HmType", module = "symrs.logic.lambda_calc")]
#[derive(Clone, PartialEq, Eq)]
struct PyHmType(native::HmType);

#[pymethods]
impl PyHmType {
    #[classattr]
    const BOOL: Self = Self(native::HmType::Bool);

    #[classattr]
    const INT: Self = Self(native::HmType::Int);

    #[staticmethod]
    fn var(variable: PyTypeVariable) -> Self {
        Self(native::HmType::Var(variable.0))
    }

    #[staticmethod]
    fn arrow(domain: &Self, range: &Self) -> Self {
        Self(native::HmType::Arrow(
            Box::new(domain.0.clone()),
            Box::new(range.0.clone()),
        ))
    }

    /// The node kind: ``var``, ``bool``, ``int``, or ``arrow``.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.0 {
            native::HmType::Var(_) => "var",
            native::HmType::Bool => "bool",
            native::HmType::Int => "int",
            native::HmType::Arrow(..) => "arrow",
        }
    }

    #[getter]
    fn variable(&self) -> Option<PyTypeVariable> {
        match self.0 {
            native::HmType::Var(variable) => Some(PyTypeVariable(variable)),
            _ => None,
        }
    }

    #[getter]
    fn domain(&self) -> Option<Self> {
        match &self.0 {
            native::HmType::Arrow(domain, _) => Some(Self(domain.as_ref().clone())),
            _ => None,
        }
    }

    #[getter]
    fn range(&self) -> Option<Self> {
        match &self.0 {
            native::HmType::Arrow(_, range) => Some(Self(range.as_ref().clone())),
            _ => None,
        }
    }

    fn __repr__(&self) -> String {
        render_hm_type(&self.0, 0, 0)
    }
}

/// Universally quantified variables and their monotype scope.
#[pyclass(
    frozen,
    eq,
    from_py_object,
    name = "Scheme",
    module = "symrs.logic.lambda_calc"
)]
#[derive(Clone, PartialEq, Eq)]
struct PyScheme(native::Scheme);

#[pymethods]
impl PyScheme {
    #[new]
    fn new(quantified: Vec<PyTypeVariable>, ty: &PyHmType) -> Self {
        Self(native::Scheme::new(
            quantified.into_iter().map(|variable| variable.0).collect(),
            ty.0.clone(),
        ))
    }

    #[staticmethod]
    fn monomorphic(ty: &PyHmType) -> Self {
        Self(native::Scheme::monomorphic(ty.0.clone()))
    }

    #[getter]
    fn quantified(&self) -> Vec<PyTypeVariable> {
        self.0
            .quantified()
            .iter()
            .copied()
            .map(PyTypeVariable)
            .collect()
    }

    #[getter]
    fn ty(&self) -> PyHmType {
        PyHmType(self.0.ty().clone())
    }

    fn __repr__(&self) -> String {
        let quantified: Vec<u64> = self
            .0
            .quantified()
            .iter()
            .map(|variable| variable.0)
            .collect();
        format!(
            "Scheme(quantified={quantified:?}, ty={})",
            render_hm_type(self.0.ty(), 0, 0)
        )
    }
}

/// Why inference emitted a type equality.
#[pyclass(
    frozen,
    eq,
    name = "ConstraintReason",
    module = "symrs.logic.lambda_calc"
)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum PyConstraintReason {
    Application,
    IfCondition,
    IfBranches,
}

/// One equality emitted by Algorithm W before substitution.
#[pyclass(
    frozen,
    eq,
    name = "TypeConstraint",
    module = "symrs.logic.lambda_calc"
)]
#[derive(Clone, PartialEq, Eq)]
struct PyTypeConstraint(native::TypeConstraint);

#[pymethods]
impl PyTypeConstraint {
    #[getter]
    fn reason(&self) -> PyConstraintReason {
        self.0.reason().into()
    }

    #[getter]
    fn left(&self) -> PyHmType {
        PyHmType(self.0.sides().0.clone())
    }

    #[getter]
    fn right(&self) -> PyHmType {
        PyHmType(self.0.sides().1.clone())
    }

    fn __repr__(&self) -> String {
        format!(
            "TypeConstraint(reason={}, left={}, right={})",
            constraint_reason_name(self.0.reason()),
            render_hm_type(self.0.sides().0, 0, 0),
            render_hm_type(self.0.sides().1, 0, 0)
        )
    }
}

/// An idempotent Hindley–Milner substitution.
#[pyclass(
    frozen,
    eq,
    name = "HmSubstitution",
    module = "symrs.logic.lambda_calc"
)]
#[derive(Clone, PartialEq, Eq)]
struct PyHmSubstitution(native::HmSubstitution);

#[pymethods]
impl PyHmSubstitution {
    /// Solves type variables, keyed by variable identifier.
    #[getter]
    fn bindings(&self) -> BTreeMap<u64, PyHmType> {
        self.0
            .bindings()
            .iter()
            .map(|(variable, ty)| (variable.0, PyHmType(ty.clone())))
            .collect()
    }

    #[pyo3(signature = (ty, limits=None))]
    fn apply(
        &self,
        py: Python<'_>,
        ty: &PyHmType,
        limits: Option<&PyLogicLimits>,
    ) -> PyResult<PyHmType> {
        let substitution = self.0.clone();
        let ty = ty.0.clone();
        with_limits(py, limits, move |limits| substitution.apply(&ty, limits)).map(PyHmType)
    }

    fn __repr__(&self) -> String {
        let bindings: Vec<String> = self
            .0
            .bindings()
            .iter()
            .map(|(variable, ty)| format!("t{}={}", variable.0, render_hm_type(ty, 0, 0)))
            .collect();
        format!("HmSubstitution({})", bindings.join(", "))
    }
}

/// The principal scheme, solved substitution, and constraint trace of W.
#[pyclass(frozen, eq, name = "HmInference", module = "symrs.logic.lambda_calc")]
#[derive(Clone, PartialEq, Eq)]
struct PyHmInference(native::HmInference);

#[pymethods]
impl PyHmInference {
    #[getter]
    fn scheme(&self) -> PyScheme {
        PyScheme(self.0.scheme().clone())
    }

    #[getter]
    fn substitution(&self) -> PyHmSubstitution {
        PyHmSubstitution(self.0.substitution().clone())
    }

    #[getter]
    fn constraints(&self) -> Vec<PyTypeConstraint> {
        self.0
            .constraints()
            .iter()
            .cloned()
            .map(PyTypeConstraint)
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "HmInference(scheme={}, constraints={})",
            self.scheme().__repr__(),
            self.0.constraints().len()
        )
    }
}

/// Propositions of the simply typed calculus: atoms, implications,
/// products, and sums. Atoms are rigid.
#[pyclass(
    frozen,
    eq,
    from_py_object,
    name = "StlcType",
    module = "symrs.logic.lambda_calc"
)]
#[derive(Clone, PartialEq, Eq)]
struct PyStlcType(native::StlcType);

#[pymethods]
impl PyStlcType {
    #[staticmethod]
    fn atom(name: String) -> Self {
        Self(native::StlcType::Atom(name))
    }

    #[staticmethod]
    fn arrow(domain: &Self, range: &Self) -> Self {
        Self(native::StlcType::Arrow(
            Box::new(domain.0.clone()),
            Box::new(range.0.clone()),
        ))
    }

    #[staticmethod]
    fn product(left: &Self, right: &Self) -> Self {
        Self(native::StlcType::Product(
            Box::new(left.0.clone()),
            Box::new(right.0.clone()),
        ))
    }

    #[staticmethod]
    fn sum(left: &Self, right: &Self) -> Self {
        Self(native::StlcType::Sum(
            Box::new(left.0.clone()),
            Box::new(right.0.clone()),
        ))
    }

    /// The node kind: ``atom``, ``arrow``, ``product``, or ``sum``.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.0 {
            native::StlcType::Atom(_) => "atom",
            native::StlcType::Arrow(..) => "arrow",
            native::StlcType::Product(..) => "product",
            native::StlcType::Sum(..) => "sum",
        }
    }

    #[getter]
    fn name(&self) -> Option<String> {
        match &self.0 {
            native::StlcType::Atom(name) => Some(name.clone()),
            _ => None,
        }
    }

    #[getter]
    fn domain(&self) -> Option<Self> {
        match &self.0 {
            native::StlcType::Arrow(domain, _) => Some(Self(domain.as_ref().clone())),
            _ => None,
        }
    }

    #[getter]
    fn range(&self) -> Option<Self> {
        match &self.0 {
            native::StlcType::Arrow(_, range) => Some(Self(range.as_ref().clone())),
            _ => None,
        }
    }

    #[getter]
    fn left(&self) -> Option<Self> {
        match &self.0 {
            native::StlcType::Product(left, _) | native::StlcType::Sum(left, _) => {
                Some(Self(left.as_ref().clone()))
            }
            _ => None,
        }
    }

    #[getter]
    fn right(&self) -> Option<Self> {
        match &self.0 {
            native::StlcType::Product(_, right) | native::StlcType::Sum(_, right) => {
                Some(Self(right.as_ref().clone()))
            }
            _ => None,
        }
    }

    fn __repr__(&self) -> String {
        render_stlc_type(&self.0, 0, 0)
    }
}

/// An explicitly typed natural-deduction proof term.
#[pyclass(frozen, eq, name = "StlcTerm", module = "symrs.logic.lambda_calc")]
#[derive(Clone, PartialEq, Eq)]
struct PyStlcTerm(native::StlcTerm);

#[pymethods]
impl PyStlcTerm {
    #[staticmethod]
    fn var(name: String) -> Self {
        Self(native::StlcTerm::Var(name))
    }

    #[staticmethod]
    fn lambda_(parameter: String, parameter_type: &PyStlcType, body: &Self) -> Self {
        Self(native::StlcTerm::Lambda {
            parameter,
            parameter_type: parameter_type.0.clone(),
            body: Box::new(body.0.clone()),
        })
    }

    #[staticmethod]
    fn apply(function: &Self, argument: &Self) -> Self {
        Self(native::StlcTerm::Apply(
            Box::new(function.0.clone()),
            Box::new(argument.0.clone()),
        ))
    }

    #[staticmethod]
    fn pair(first: &Self, second: &Self) -> Self {
        Self(native::StlcTerm::Pair(
            Box::new(first.0.clone()),
            Box::new(second.0.clone()),
        ))
    }

    #[staticmethod]
    fn first(pair: &Self) -> Self {
        Self(native::StlcTerm::First(Box::new(pair.0.clone())))
    }

    #[staticmethod]
    fn second(pair: &Self) -> Self {
        Self(native::StlcTerm::Second(Box::new(pair.0.clone())))
    }

    #[staticmethod]
    fn in_left(value: &Self, right_type: &PyStlcType) -> Self {
        Self(native::StlcTerm::InLeft {
            value: Box::new(value.0.clone()),
            right_type: right_type.0.clone(),
        })
    }

    #[staticmethod]
    fn in_right(left_type: &PyStlcType, value: &Self) -> Self {
        Self(native::StlcTerm::InRight {
            left_type: left_type.0.clone(),
            value: Box::new(value.0.clone()),
        })
    }

    #[staticmethod]
    fn case(
        scrutinee: &Self,
        left_name: String,
        left_branch: &Self,
        right_name: String,
        right_branch: &Self,
    ) -> Self {
        Self(native::StlcTerm::Case {
            scrutinee: Box::new(scrutinee.0.clone()),
            left_name,
            left_branch: Box::new(left_branch.0.clone()),
            right_name,
            right_branch: Box::new(right_branch.0.clone()),
        })
    }

    /// The node kind.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.0 {
            native::StlcTerm::Var(_) => "var",
            native::StlcTerm::Lambda { .. } => "lambda",
            native::StlcTerm::Apply(..) => "apply",
            native::StlcTerm::Pair(..) => "pair",
            native::StlcTerm::First(..) => "first",
            native::StlcTerm::Second(..) => "second",
            native::StlcTerm::InLeft { .. } => "in_left",
            native::StlcTerm::InRight { .. } => "in_right",
            native::StlcTerm::Case { .. } => "case",
        }
    }
}

/// Replaces free `variable` occurrences without capturing free names of
/// `replacement`.
#[pyfunction]
#[pyo3(signature = (term, variable, replacement, limits=None))]
fn substitute(
    py: Python<'_>,
    term: &PyLambdaTerm,
    variable: String,
    replacement: &PyLambdaTerm,
    limits: Option<&PyLogicLimits>,
) -> PyResult<PyLambdaTerm> {
    let term = term.0.clone();
    let replacement = replacement.0.clone();
    with_limits(py, limits, move |limits| {
        native::substitute(&term, &variable, &replacement, limits)
    })
    .map(PyLambdaTerm)
}

/// Tests λ-equivalence modulo binder renaming.
#[pyfunction]
#[pyo3(signature = (left, right, limits=None))]
fn alpha_equivalent(
    py: Python<'_>,
    left: &PyLambdaTerm,
    right: &PyLambdaTerm,
    limits: Option<&PyLogicLimits>,
) -> PyResult<bool> {
    let left = left.0.clone();
    let right = right.0.clone();
    with_limits(py, limits, move |limits| {
        native::alpha_equivalent(&left, &right, limits)
    })
}

/// Contracts one redex under the selected strategy and rules.
#[pyfunction]
#[pyo3(signature = (term, strategy, rules, limits=None))]
fn reduce_once(
    py: Python<'_>,
    term: &PyLambdaTerm,
    strategy: PyLambdaStrategy,
    rules: PyLambdaRules,
    limits: Option<&PyLogicLimits>,
) -> PyResult<Option<PyLambdaStep>> {
    let term = term.0.clone();
    with_limits(py, limits, move |limits| {
        native::reduce_once(&term, strategy.into(), rules.into(), limits)
    })
    .map(|step| step.map(PyLambdaStep))
}

/// Reduces until the selected strategy stops.
///
/// A weak call-by-value result need not be a full normal form, and on an open
/// term it may not be a value.
#[pyfunction]
#[pyo3(signature = (term, strategy, rules, limits=None))]
fn normalize(
    py: Python<'_>,
    term: &PyLambdaTerm,
    strategy: PyLambdaStrategy,
    rules: PyLambdaRules,
    limits: Option<&PyLogicLimits>,
) -> PyResult<PyLambdaTerm> {
    let term = term.0.clone();
    with_limits(py, limits, move |limits| {
        native::normalize(&term, strategy.into(), rules.into(), limits)
    })
    .map(PyLambdaTerm)
}

/// Returns every contraction from the source term to a strategy terminal.
#[pyfunction]
#[pyo3(signature = (term, strategy, rules, limits=None))]
fn reduce_trace(
    py: Python<'_>,
    term: &PyLambdaTerm,
    strategy: PyLambdaStrategy,
    rules: PyLambdaRules,
    limits: Option<&PyLogicLimits>,
) -> PyResult<Vec<PyLambdaStep>> {
    let term = term.0.clone();
    with_limits(py, limits, move |limits| {
        native::reduce_trace(&term, strategy.into(), rules.into(), limits)
    })
    .map(|steps| steps.into_iter().map(PyLambdaStep).collect())
}

/// Searches for a common reduct up to `max_contractions` from each input.
///
/// The endpoints are compared modulo α-equivalence, including at bound zero.
/// A report with ``is_joined == False`` only states that no witness was found
/// within the bound.
#[pyfunction]
#[pyo3(signature = (left, right, rules, max_contractions, limits=None))]
fn joinability(
    py: Python<'_>,
    left: &PyLambdaTerm,
    right: &PyLambdaTerm,
    rules: PyLambdaRules,
    max_contractions: usize,
    limits: Option<&PyLogicLimits>,
) -> PyResult<PyJoinability> {
    let left = left.0.clone();
    let right = right.0.clone();
    with_limits(py, limits, move |limits| {
        native::joinability(&left, &right, rules.into(), max_contractions, limits)
    })
    .map(PyJoinability)
}

/// Encodes a Boolean as a two-argument selector.
#[pyfunction]
#[pyo3(signature = (value, limits=None))]
fn church_bool(
    py: Python<'_>,
    value: bool,
    limits: Option<&PyLogicLimits>,
) -> PyResult<PyLambdaTerm> {
    with_limits(py, limits, move |limits| native::church_bool(value, limits)).map(PyLambdaTerm)
}

/// Encodes ``n`` as ``λf. λx. fⁿ x``.
#[pyfunction]
#[pyo3(signature = (n, limits=None))]
fn church_numeral(
    py: Python<'_>,
    n: usize,
    limits: Option<&PyLogicLimits>,
) -> PyResult<PyLambdaTerm> {
    with_limits(py, limits, move |limits| native::church_numeral(n, limits)).map(PyLambdaTerm)
}

/// Recognizes Church Booleans modulo binder renaming without reducing.
#[pyfunction]
#[pyo3(signature = (term, limits=None))]
fn as_church_bool(
    py: Python<'_>,
    term: &PyLambdaTerm,
    limits: Option<&PyLogicLimits>,
) -> PyResult<Option<bool>> {
    let term = term.0.clone();
    with_limits(py, limits, move |limits| {
        native::as_church_bool(&term, limits)
    })
}

/// Recognizes Church numerals modulo binder renaming without reducing.
///
/// Use beta-only normalization before decoding a computed numeral: eta
/// contracts the usual Church encoding of one.
#[pyfunction]
#[pyo3(signature = (term, limits=None))]
fn as_church_numeral(
    py: Python<'_>,
    term: &PyLambdaTerm,
    limits: Option<&PyLogicLimits>,
) -> PyResult<Option<usize>> {
    let term = term.0.clone();
    with_limits(py, limits, move |limits| {
        native::as_church_numeral(&term, limits)
    })
}

/// Eliminates an abstraction of `variable` over an open SKI expression.
#[pyfunction]
#[pyo3(signature = (variable, term, limits=None))]
fn bracket_abstract(
    py: Python<'_>,
    variable: String,
    term: &PySkiTerm,
    limits: Option<&PyLogicLimits>,
) -> PyResult<PySkiTerm> {
    let term = term.0.clone();
    with_limits(py, limits, move |limits| {
        native::bracket_abstract(&variable, &term, limits)
    })
    .map(PySkiTerm)
}

/// Translates a λ-term by eliminating abstractions from the innermost binder.
#[pyfunction]
#[pyo3(signature = (term, limits=None))]
fn to_ski(
    py: Python<'_>,
    term: &PyLambdaTerm,
    limits: Option<&PyLogicLimits>,
) -> PyResult<PySkiTerm> {
    let term = term.0.clone();
    with_limits(py, limits, move |limits| native::to_ski(&term, limits)).map(PySkiTerm)
}

/// Expands S, K, and I to their standard closed λ-definitions.
#[pyfunction]
#[pyo3(signature = (term, limits=None))]
fn from_ski(
    py: Python<'_>,
    term: &PySkiTerm,
    limits: Option<&PyLogicLimits>,
) -> PyResult<PyLambdaTerm> {
    let term = term.0.clone();
    with_limits(py, limits, move |limits| native::from_ski(&term, limits)).map(PyLambdaTerm)
}

/// Contracts the leftmost-outermost SKI redex, if any.
#[pyfunction]
#[pyo3(signature = (term, limits=None))]
fn reduce_ski_once(
    py: Python<'_>,
    term: &PySkiTerm,
    limits: Option<&PyLogicLimits>,
) -> PyResult<Option<PySkiTerm>> {
    let term = term.0.clone();
    with_limits(py, limits, move |limits| {
        native::reduce_ski_once(&term, limits)
    })
    .map(|step| step.map(PySkiTerm))
}

/// Performs leftmost-outermost SKI contraction until no redex remains.
#[pyfunction]
#[pyo3(signature = (term, limits=None))]
fn normalize_ski(
    py: Python<'_>,
    term: &PySkiTerm,
    limits: Option<&PyLogicLimits>,
) -> PyResult<PySkiTerm> {
    let term = term.0.clone();
    with_limits(py, limits, move |limits| {
        native::normalize_ski(&term, limits)
    })
    .map(PySkiTerm)
}

/// Runs Algorithm W, generalizing at let bindings.
///
/// `assumptions` maps free term variables to their schemes. Each quantified
/// environment variable is renamed per use; unquantified variables denote the
/// same unknown type. Unbound names, infinite types, and mismatches raise
/// `ValueError`.
#[pyfunction]
#[pyo3(signature = (term, assumptions=None, limits=None))]
fn infer_hm(
    py: Python<'_>,
    term: &PyHmExpr,
    assumptions: Option<BTreeMap<String, PyScheme>>,
    limits: Option<&PyLogicLimits>,
) -> PyResult<PyHmInference> {
    let term = term.0.clone();
    let assumptions = scheme_environment(assumptions);
    with_limits(py, limits, move |limits| {
        native::infer_hm(&term, &assumptions, limits)
    })
    .map(PyHmInference)
}

/// Synthesizes the type of an explicitly typed proof term.
#[pyfunction]
#[pyo3(signature = (term, context=None, limits=None))]
fn stlc_type(
    py: Python<'_>,
    term: &PyStlcTerm,
    context: Option<BTreeMap<String, PyStlcType>>,
    limits: Option<&PyLogicLimits>,
) -> PyResult<PyStlcType> {
    let term = term.0.clone();
    let context = stlc_context(context);
    with_limits(py, limits, move |limits| {
        native::stlc_type(&term, &context, limits)
    })
    .map(PyStlcType)
}

/// Checks that a proof term proves exactly `goal` under `context`.
#[pyfunction]
#[pyo3(signature = (term, context, goal, limits=None))]
fn check_stlc(
    py: Python<'_>,
    term: &PyStlcTerm,
    context: Option<BTreeMap<String, PyStlcType>>,
    goal: &PyStlcType,
    limits: Option<&PyLogicLimits>,
) -> PyResult<()> {
    let term = term.0.clone();
    let context = stlc_context(context);
    let goal = goal.0.clone();
    with_limits(py, limits, move |limits| {
        native::check_stlc(&term, &context, &goal, limits)
    })
}

fn with_limits<T: Send>(
    py: Python<'_>,
    limits: Option<&PyLogicLimits>,
    operation: impl FnOnce(&LogicLimits) -> Result<T, LogicError> + Send,
) -> PyResult<T> {
    let limits = PyLogicLimits::native(limits);
    py.detach(move || operation(&limits)).map_err(symrs_error)
}

fn scheme_environment(
    assumptions: Option<BTreeMap<String, PyScheme>>,
) -> BTreeMap<String, native::Scheme> {
    assumptions
        .unwrap_or_default()
        .into_iter()
        .map(|(name, scheme)| (name, scheme.0))
        .collect()
}

fn stlc_context(
    context: Option<BTreeMap<String, PyStlcType>>,
) -> BTreeMap<String, native::StlcType> {
    context
        .unwrap_or_default()
        .into_iter()
        .map(|(name, ty)| (name, ty.0))
        .collect()
}

fn render_lambda(term: &native::LambdaTerm, minimum: u8, depth: usize) -> String {
    if depth >= 128 {
        return "…".to_owned();
    }
    let (text, precedence) = match term.view() {
        native::LambdaView::Var(name) => (name.to_owned(), 3),
        native::LambdaView::Abs(parameter, body) => (
            format!("λ{parameter}. {}", render_lambda(body, 0, depth + 1)),
            0,
        ),
        native::LambdaView::App(function, argument) => (
            format!(
                "{} {}",
                render_lambda(function, 1, depth + 1),
                render_lambda(argument, 2, depth + 1)
            ),
            1,
        ),
    };
    if precedence < minimum {
        format!("({text})")
    } else {
        text
    }
}

fn render_ski(term: &native::SkiTerm, minimum: u8, depth: usize) -> String {
    if depth >= 128 {
        return "…".to_owned();
    }
    let (text, precedence) = match term.view() {
        native::SkiView::S => ("S".to_owned(), 3),
        native::SkiView::K => ("K".to_owned(), 3),
        native::SkiView::I => ("I".to_owned(), 3),
        native::SkiView::Var(name) => (name.to_owned(), 3),
        native::SkiView::App(function, argument) => (
            format!(
                "{} {}",
                render_ski(function, 1, depth + 1),
                render_ski(argument, 2, depth + 1)
            ),
            1,
        ),
    };
    if precedence < minimum {
        format!("({text})")
    } else {
        text
    }
}

fn render_hm_type(ty: &native::HmType, minimum: u8, depth: usize) -> String {
    if depth >= 128 {
        return "…".to_owned();
    }
    let (text, precedence) = match ty {
        native::HmType::Var(variable) => (format!("t{}", variable.0), 3),
        native::HmType::Bool => ("Bool".to_owned(), 3),
        native::HmType::Int => ("Int".to_owned(), 3),
        native::HmType::Arrow(domain, range) => (
            format!(
                "{} -> {}",
                render_hm_type(domain, 2, depth + 1),
                render_hm_type(range, 1, depth + 1)
            ),
            1,
        ),
    };
    if precedence < minimum {
        format!("({text})")
    } else {
        text
    }
}

fn render_stlc_type(ty: &native::StlcType, minimum: u8, depth: usize) -> String {
    if depth >= 128 {
        return "…".to_owned();
    }
    let (text, precedence) = match ty {
        native::StlcType::Atom(name) => (name.clone(), 3),
        native::StlcType::Arrow(domain, range) => (
            format!(
                "{} -> {}",
                render_stlc_type(domain, 3, depth + 1),
                render_stlc_type(range, 1, depth + 1)
            ),
            1,
        ),
        native::StlcType::Product(left, right) => (
            format!(
                "{} × {}",
                render_stlc_type(left, 3, depth + 1),
                render_stlc_type(right, 3, depth + 1)
            ),
            2,
        ),
        native::StlcType::Sum(left, right) => (
            format!(
                "{} + {}",
                render_stlc_type(left, 3, depth + 1),
                render_stlc_type(right, 3, depth + 1)
            ),
            2,
        ),
    };
    if precedence < minimum {
        format!("({text})")
    } else {
        text
    }
}

fn rule_name(rule: native::LambdaRule) -> &'static str {
    match rule {
        native::LambdaRule::Beta => "Beta",
        native::LambdaRule::Eta => "Eta",
    }
}

fn branch_name(branch: native::LambdaBranch) -> &'static str {
    match branch {
        native::LambdaBranch::Body => "Body",
        native::LambdaBranch::Function => "Function",
        native::LambdaBranch::Argument => "Argument",
    }
}

fn constraint_reason_name(reason: native::ConstraintReason) -> &'static str {
    match reason {
        native::ConstraintReason::Application => "Application",
        native::ConstraintReason::IfCondition => "IfCondition",
        native::ConstraintReason::IfBranches => "IfBranches",
    }
}

impl From<PyLambdaStrategy> for native::LambdaStrategy {
    fn from(value: PyLambdaStrategy) -> Self {
        match value {
            PyLambdaStrategy::NormalOrder => Self::NormalOrder,
            PyLambdaStrategy::CallByValue => Self::CallByValue,
        }
    }
}

impl From<PyLambdaRules> for native::LambdaRules {
    fn from(value: PyLambdaRules) -> Self {
        match value {
            PyLambdaRules::Beta => Self::Beta,
            PyLambdaRules::BetaEta => Self::BetaEta,
        }
    }
}

impl From<native::LambdaRule> for PyLambdaRule {
    fn from(value: native::LambdaRule) -> Self {
        match value {
            native::LambdaRule::Beta => Self::Beta,
            native::LambdaRule::Eta => Self::Eta,
        }
    }
}

impl From<native::LambdaBranch> for PyLambdaBranch {
    fn from(value: native::LambdaBranch) -> Self {
        match value {
            native::LambdaBranch::Body => Self::Body,
            native::LambdaBranch::Function => Self::Function,
            native::LambdaBranch::Argument => Self::Argument,
        }
    }
}

impl From<native::ConstraintReason> for PyConstraintReason {
    fn from(value: native::ConstraintReason) -> Self {
        match value {
            native::ConstraintReason::Application => Self::Application,
            native::ConstraintReason::IfCondition => Self::IfCondition,
            native::ConstraintReason::IfBranches => Self::IfBranches,
        }
    }
}

fn lambda_latex(term: &native::LambdaTerm) -> String {
    use native::LambdaView::*;

    match term.view() {
        Var(name) => symbol_latex(name),
        Abs(parameter, body) => format!(
            r"\left(\lambda {}.\,{}\right)",
            symbol_latex(parameter),
            lambda_latex(body),
        ),
        App(function, argument) => format!(
            r"\left({}\;{}\right)",
            lambda_latex(function),
            lambda_latex(argument),
        ),
    }
}

fn ski_latex(term: &native::SkiTerm) -> String {
    use native::SkiView::*;

    match term.view() {
        S => r"\mathsf{S}".into(),
        K => r"\mathsf{K}".into(),
        I => r"\mathsf{I}".into(),
        Var(name) => symbol_latex(name),
        App(function, argument) => format!(
            r"\left({}\;{}\right)",
            ski_latex(function),
            ski_latex(argument),
        ),
    }
}
