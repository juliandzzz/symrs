//! Exact symbolic solution sets for univariate equations and inequalities.

use pyo3::prelude::*;
use pyo3::types::PyDict;
use symrs::math::solving::equations::inequalities::AlgebraicSet;
use symrs::math::transcendental_solver::{
    SetDomain, SymbolicSet, TranscendentalSolveOptions, solve_transcendental_with,
};
use symrs::{Expr, RealAlgebraic};

use super::roots::{RealRoot, real_algebraic_latex};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex, symbol_latex};
use crate::support::{PyErrorMapping, symrs_error};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PySymbolicSet>()?;
    module.add_function(wrap_pyfunction!(solve_transcendental, module)?)
}

/// Solve an expression equal to zero, an Eq, or a binary Eq/Equal expression
/// on real branches.
///
/// Returns a SymbolicSet. Scalar symbols are real, and variable-exponent
/// powers use the positive-base real branch. Unresolved root conditions
/// remain attached to the individual expressions in the result. Unsupported
/// equations raise an exception rather than returning an empty set.
#[pyfunction]
fn solve_transcendental(
    py: Python<'_>,
    equation: &Bound<'_, PyAny>,
    var: &Bound<'_, PyAny>,
) -> PyResult<PySymbolicSet> {
    let equation = super::coerce_equation(equation)?;
    let var = PyExpr::coerce_symbol(var)?;
    py.detach(|| {
        use symrs::math::declarations::{parameter_assumptions, strip_symbol_declarations_for};
        let assumptions = parameter_assumptions(&equation, &var).map_err(symrs_error)?;
        let clean_equation = strip_symbol_declarations_for(&equation, &var);
        solve_transcendental_with(
            &clean_equation,
            &var,
            TranscendentalSolveOptions::new().with_assumptions(&assumptions),
        )
        .map(|set| PySymbolicSet(Set::Symbolic(set)))
        .map_err(PyErrorMapping::into_py_err)
    })
}

/// An exact symbolic subset of the real line.
#[pyclass(frozen, name = "SymbolicSet", module = "symrs")]
pub(super) struct PySymbolicSet(Set);

enum Set {
    Symbolic(SymbolicSet),
    Algebraic(AlgebraicSet),
}

impl PySymbolicSet {
    pub(super) fn from_algebraic_set(set: AlgebraicSet) -> Self {
        Self(Set::Algebraic(set))
    }
}

#[pymethods]
impl PySymbolicSet {
    fn __str__(&self) -> String {
        self.format(SetNotation::Text)
    }

    fn __repr__(&self) -> String {
        format!("SymbolicSet({})", self.__str__())
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&self.format(SetNotation::Latex))
    }

    /// Return True or False for decidable membership, or None if unresolved.
    fn contains(&self, py: Python<'_>, value: &Bound<'_, PyAny>) -> PyResult<Option<bool>> {
        match &self.0 {
            Set::Symbolic(set) => {
                if value.is_instance_of::<RealRoot>() {
                    return Ok(None);
                }
                let value = PyExpr::coerce_expr(value)?;
                Ok(py.detach(|| set.contains(&value)))
            }
            Set::Algebraic(set) => {
                if let Ok(root) = value.cast::<RealRoot>() {
                    let root = root.borrow().value.clone();
                    return py
                        .detach(|| set.contains(&root))
                        .map(Some)
                        .map_err(PyErrorMapping::into_py_err);
                }
                let expr = PyExpr::coerce_expr(value)?;
                py.detach(|| set.contains_expression(&expr))
                    .map_err(PyErrorMapping::into_py_err)
            }
        }
    }

    /// Return a recursive dict with a kind tag and the corresponding fields:
    ///
    /// - empty: no fields.
    /// - finite: elements (a list of Expr or exact RealRoot certificates).
    /// - interval: lower and upper (Expr, RealRoot or None), left_open and right_open.
    /// - image: param and expr (Expr), domain ("reals" or "integers").
    /// - domain: domain ("reals" or "integers").
    /// - union and intersection: sets (a list of nested dicts).
    /// - complement: universe and excluded (nested dicts).
    fn as_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        match &self.0 {
            Set::Symbolic(set) => encode_set(py, set),
            Set::Algebraic(set) => encode_algebraic_set(py, set),
        }
    }
}

impl PySymbolicSet {
    fn format(&self, notation: SetNotation) -> String {
        match &self.0 {
            Set::Symbolic(set) => notation.symbolic(set),
            Set::Algebraic(set) => notation.algebraic(set),
        }
    }
}

#[derive(Clone, Copy)]
enum SetNotation {
    Text,
    Latex,
}

impl SetNotation {
    fn symbolic(self, set: &SymbolicSet) -> String {
        let expr = |value: &Expr| match self {
            Self::Text => value.to_string(),
            Self::Latex => latex(value),
        };
        match set {
            SymbolicSet::Empty => self.choose("∅", r"\varnothing").to_owned(),
            SymbolicSet::Finite(elements) => self.finite(elements.iter().map(expr)),
            SymbolicSet::Interval {
                lower,
                upper,
                left_open,
                right_open,
            } => self.interval(
                lower.as_ref().map(expr),
                upper.as_ref().map(expr),
                *left_open,
                *right_open,
            ),
            SymbolicSet::ImageSet {
                param,
                expr: value,
                domain,
            } => {
                let parameter = match self {
                    Self::Text => param.name().to_owned(),
                    Self::Latex => symbol_latex(param.name()),
                };
                let separator = self.choose(" | ", r"\mid ");
                let membership = self.choose(" ∈ ", r"\in ");
                self.enclose(
                    "{",
                    "}",
                    &format!(
                        "{}{separator}{parameter}{membership}{}",
                        expr(value),
                        self.domain(*domain),
                    ),
                )
            }
            SymbolicSet::MultiImageSet {
                params,
                expr: value,
            } => {
                let names = params
                    .iter()
                    .map(|p| match self {
                        Self::Text => p.name().to_owned(),
                        Self::Latex => symbol_latex(p.name()),
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                let separator = self.choose(" | ", r"\mid ");
                let membership = self.choose(" ∈ ", r"\in ");
                self.enclose(
                    "{",
                    "}",
                    &format!(
                        "{}{separator}{names}{membership}{}",
                        expr(value),
                        self.domain(SetDomain::Integers)
                    ),
                )
            }
            SymbolicSet::Domain(domain) => self.domain(*domain).to_owned(),
            SymbolicSet::Union(sets) | SymbolicSet::Intersection(sets) => {
                let operator = if matches!(set, SymbolicSet::Union(_)) {
                    self.union()
                } else {
                    self.choose(" ∩ ", r" \cap ")
                };
                sets.iter()
                    .map(|set| self.operand(set))
                    .collect::<Vec<_>>()
                    .join(operator)
            }
            SymbolicSet::Complement { universe, excluded } => format!(
                "{}{}{}",
                self.operand(universe),
                self.choose(" ∖ ", r" \setminus "),
                self.operand(excluded),
            ),
        }
    }

    fn algebraic(self, set: &AlgebraicSet) -> String {
        let root = |value: &RealAlgebraic| match self {
            Self::Text => value.to_string(),
            Self::Latex => real_algebraic_latex(value),
        };
        let mut parts = set
            .intervals
            .iter()
            .map(|interval| {
                self.interval(
                    interval.lower.as_ref().map(root),
                    interval.upper.as_ref().map(root),
                    interval.left_open,
                    interval.right_open,
                )
            })
            .collect::<Vec<_>>();
        if !set.points.is_empty() {
            parts.push(self.finite(set.points.iter().map(root)));
        }
        if parts.is_empty() {
            self.choose("∅", r"\varnothing").to_owned()
        } else {
            parts.join(self.union())
        }
    }

    fn operand(self, set: &SymbolicSet) -> String {
        let body = self.symbolic(set);
        if matches!(
            set,
            SymbolicSet::Union(_) | SymbolicSet::Intersection(_) | SymbolicSet::Complement { .. }
        ) {
            self.enclose("(", ")", &body)
        } else {
            body
        }
    }

    fn finite(self, values: impl Iterator<Item = String>) -> String {
        self.enclose("{", "}", &values.collect::<Vec<_>>().join(", "))
    }

    fn interval(
        self,
        lower: Option<String>,
        upper: Option<String>,
        left_open: bool,
        right_open: bool,
    ) -> String {
        let left = if lower.is_none() || left_open {
            "("
        } else {
            "["
        };
        let right = if upper.is_none() || right_open {
            ")"
        } else {
            "]"
        };
        let lower = lower.as_deref().unwrap_or(self.choose("-∞", r"-\infty"));
        let upper = upper.as_deref().unwrap_or(self.choose("∞", r"\infty"));
        self.enclose(left, right, &format!("{lower}, {upper}"))
    }

    fn enclose(self, left: &str, right: &str, body: &str) -> String {
        match (self, left) {
            (Self::Text, _) => format!("{left}{body}{right}"),
            (Self::Latex, "{") => format!(r"\left\{{{body}\right\}}"),
            (Self::Latex, _) => format!(r"\left{left}{body}\right{right}"),
        }
    }

    fn domain(self, domain: SetDomain) -> &'static str {
        match domain {
            SetDomain::Reals => self.choose("ℝ", r"\mathbb{R}"),
            SetDomain::Integers => self.choose("ℤ", r"\mathbb{Z}"),
            SetDomain::Complex => self.choose("ℂ", r"\mathbb{C}"),
        }
    }

    fn union(self) -> &'static str {
        self.choose(" ∪ ", r" \cup ")
    }

    fn choose<'a>(self, text: &'a str, latex: &'a str) -> &'a str {
        match self {
            Self::Text => text,
            Self::Latex => latex,
        }
    }
}

fn encode_algebraic_set<'py>(py: Python<'py>, set: &AlgebraicSet) -> PyResult<Bound<'py, PyDict>> {
    let root = |value: &RealAlgebraic| RealRoot {
        value: value.clone(),
        multiplicity: None,
    };
    let mut parts = Vec::new();
    for interval in &set.intervals {
        symrs::check_cancelled().map_err(symrs_error)?;
        let result = PyDict::new(py);
        result.set_item("kind", "interval")?;
        result.set_item("lower", interval.lower.as_ref().map(root))?;
        result.set_item("upper", interval.upper.as_ref().map(root))?;
        result.set_item("left_open", interval.left_open)?;
        result.set_item("right_open", interval.right_open)?;
        parts.push(result);
    }
    if !set.points.is_empty() {
        let points: Vec<_> = set.points.iter().map(root).collect();
        let result = PyDict::new(py);
        result.set_item("kind", "finite")?;
        result.set_item("elements", points)?;
        parts.push(result);
    }
    match parts.len() {
        0 => encode_set(py, &SymbolicSet::Empty),
        1 => Ok(parts.pop().expect("one set component")),
        _ => {
            let result = PyDict::new(py);
            result.set_item("kind", "union")?;
            result.set_item("sets", parts)?;
            Ok(result)
        }
    }
}

fn encode_set<'py>(py: Python<'py>, set: &SymbolicSet) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    let kind = match set {
        SymbolicSet::Empty => "empty",
        SymbolicSet::Finite(elements) => {
            let elements: Vec<_> = elements.iter().cloned().map(PyExpr::from_expr).collect();
            result.set_item("elements", elements)?;
            "finite"
        }
        SymbolicSet::Interval {
            lower,
            upper,
            left_open,
            right_open,
        } => {
            result.set_item("lower", lower.clone().map(PyExpr::from_expr))?;
            result.set_item("upper", upper.clone().map(PyExpr::from_expr))?;
            result.set_item("left_open", left_open)?;
            result.set_item("right_open", right_open)?;
            "interval"
        }
        SymbolicSet::ImageSet {
            param,
            expr,
            domain,
        } => {
            result.set_item("param", PyExpr::from_expr(Expr::symbol(param.name())))?;
            result.set_item("expr", PyExpr::from_expr(expr.clone()))?;
            result.set_item("domain", domain_name(*domain))?;
            "image"
        }
        SymbolicSet::MultiImageSet { params, expr } => {
            let params: Vec<_> = params
                .iter()
                .map(|p| PyExpr::from_expr(Expr::from(p)))
                .collect();
            result.set_item("params", params)?;
            result.set_item("expr", PyExpr::from_expr(expr.clone()))?;
            result.set_item("domain", domain_name(SetDomain::Integers))?;
            "multi_image"
        }
        SymbolicSet::Domain(domain) => {
            result.set_item("domain", domain_name(*domain))?;
            "domain"
        }
        SymbolicSet::Union(sets) | SymbolicSet::Intersection(sets) => {
            let parts = sets
                .iter()
                .map(|set| encode_set(py, set))
                .collect::<PyResult<Vec<_>>>()?;
            result.set_item("sets", parts)?;
            if matches!(set, SymbolicSet::Union(_)) {
                "union"
            } else {
                "intersection"
            }
        }
        SymbolicSet::Complement { universe, excluded } => {
            result.set_item("universe", encode_set(py, universe)?)?;
            result.set_item("excluded", encode_set(py, excluded)?)?;
            "complement"
        }
    };
    result.set_item("kind", kind)?;
    Ok(result)
}

fn domain_name(domain: SetDomain) -> &'static str {
    match domain {
        SetDomain::Reals => "reals",
        SetDomain::Integers => "integers",
        SetDomain::Complex => "complex",
    }
}
