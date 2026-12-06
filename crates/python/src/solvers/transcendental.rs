//! Exact symbolic solution sets for univariate equations and inequalities.

use std::{cmp::Ordering, collections::HashSet};

use num_rational::BigRational;
use pyo3::exceptions::{PyNotImplementedError, PyOverflowError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use symrs::math::transcendental_solver::{
    SetDomain, SymbolicSet, TranscendentalSolveError,
    solve_transcendental_with_assumptions as solve_with_assumptions,
};
use symrs::{Expr, Polynomial, RationalInequalitySolution, RealAlgebraic};

use super::roots::{RealRoot, real_algebraic_latex};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex, symbol_latex};
use crate::support::symrs_error;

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
    let assumptions = crate::core::assumptions::parameter_assumptions(&equation, &var)?;
    let clean_equation = crate::core::assumptions::strip_symbol_declarations_for(&equation, &var);
    py.detach(|| solve_with_assumptions(&clean_equation, &var, &assumptions))
        .map(|set| PySymbolicSet(Set::Symbolic(set)))
        .map_err(|error| match error {
            TranscendentalSolveError::ResourceLimit => PyOverflowError::new_err(error.to_string()),
            TranscendentalSolveError::UnsupportedEquation
            | TranscendentalSolveError::UnsupportedPolynomial => {
                PyNotImplementedError::new_err(error.to_string())
            }
            TranscendentalSolveError::UndeterminedDomain => symrs_error(error),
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
    pub(super) fn from_algebraic_cells(solution: RationalInequalitySolution) -> Self {
        Self(Set::Algebraic(AlgebraicSet::from_cells(solution)))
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
                    return py.detach(|| contains_algebraic(set, &root));
                }
                let expr = PyExpr::coerce_expr(value)?;
                if set.intervals.is_empty() && set.points.is_empty() {
                    return Ok(Some(false));
                }
                let Some(rational) = expr
                    .as_rational()
                    .filter(|_| expr.domain_conditions().is_empty())
                else {
                    return Ok(None);
                };
                py.detach(|| {
                    let root =
                        RealAlgebraic::from_rational(rational.clone()).map_err(symrs_error)?;
                    contains_algebraic(set, &root)
                })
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

struct AlgebraicSet {
    intervals: Vec<AlgebraicInterval>,
    points: Vec<RealAlgebraic>,
}

struct AlgebraicInterval {
    lower: Option<RealAlgebraic>,
    upper: Option<RealAlgebraic>,
    left_open: bool,
    right_open: bool,
}

impl AlgebraicSet {
    fn from_cells(solution: RationalInequalitySolution) -> Self {
        // Each section has the same certificate in the point and adjacent sector cells.
        let included: HashSet<_> = solution.points.iter().map(certificate).collect();
        let endpoints: HashSet<_> = solution
            .intervals
            .iter()
            .flat_map(|cell| cell.lower.iter().chain(&cell.upper))
            .map(certificate)
            .collect();
        let points = solution
            .points
            .iter()
            .filter(|root| !endpoints.contains(&certificate(root)))
            .cloned()
            .collect();

        let mut intervals: Vec<AlgebraicInterval> = Vec::new();
        for cell in &solution.intervals {
            let lower = cell.lower.as_ref().map(certificate);
            let left_open = lower.is_none_or(|key| !included.contains(&key));
            let right_open = cell
                .upper
                .as_ref()
                .is_none_or(|root| !included.contains(&certificate(root)));
            if let Some(previous) = intervals.last_mut()
                && !left_open
                && previous.upper.as_ref().map(certificate) == lower
            {
                previous.upper.clone_from(&cell.upper);
                previous.right_open = right_open;
            } else {
                intervals.push(AlgebraicInterval {
                    lower: cell.lower.clone(),
                    upper: cell.upper.clone(),
                    left_open,
                    right_open,
                });
            }
        }
        Self { intervals, points }
    }
}

fn certificate(root: &RealAlgebraic) -> (&Polynomial, &BigRational, &BigRational) {
    let interval = root.isolating_interval();
    (
        root.defining_polynomial(),
        interval.lower(),
        interval.upper(),
    )
}

fn contains_algebraic(set: &AlgebraicSet, value: &RealAlgebraic) -> PyResult<Option<bool>> {
    for point in &set.points {
        if point.compare(value).map_err(symrs_error)? == Ordering::Equal {
            return Ok(Some(true));
        }
    }
    for interval in &set.intervals {
        if let Some(lower) = &interval.lower
            && match value.compare(lower).map_err(symrs_error)? {
                Ordering::Less => true,
                Ordering::Equal => interval.left_open,
                Ordering::Greater => false,
            }
        {
            continue;
        }
        if let Some(upper) = &interval.upper
            && match value.compare(upper).map_err(symrs_error)? {
                Ordering::Greater => true,
                Ordering::Equal => interval.right_open,
                Ordering::Less => false,
            }
        {
            continue;
        }
        return Ok(Some(true));
    }
    Ok(Some(false))
}

fn encode_algebraic_set<'py>(py: Python<'py>, set: &AlgebraicSet) -> PyResult<Bound<'py, PyDict>> {
    let root = |value: &RealAlgebraic| RealRoot {
        value: value.clone(),
        multiplicity: None,
    };
    let mut parts = Vec::new();
    for interval in &set.intervals {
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
    }
}
