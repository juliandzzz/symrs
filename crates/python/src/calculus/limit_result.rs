//! Certified symbolic limit values exposed as a strongly typed Python object.

use std::collections::BTreeMap;

use pyo3::basic::CompareOp;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBool;
use symrs::Expr;
use symrs::math::LimitSign;

use crate::core::expr::PyExpr;
use crate::core::latex::{inline_math, latex};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum LimitOutcomeValue {
    Finite(Expr),
    PositiveInfinity,
    NegativeInfinity,
}

/// Certified value of a symbolic real limit (finite expression or signed infinity).
#[pyclass(frozen, name = "LimitResult", module = "symrs")]
#[derive(Clone, Debug)]
pub struct PyLimitResult {
    pub(crate) inner: LimitOutcomeValue,
}

impl PyLimitResult {
    pub(crate) fn finite(expr: Expr) -> Self {
        Self {
            inner: LimitOutcomeValue::Finite(expr),
        }
    }

    pub(crate) fn infinite(sign: LimitSign) -> Self {
        let inner = match sign {
            LimitSign::Positive => LimitOutcomeValue::PositiveInfinity,
            LimitSign::Negative => LimitOutcomeValue::NegativeInfinity,
        };
        Self { inner }
    }

    pub(crate) fn from_outcome(outcome: symrs::GeneralLimitOutcome) -> PyResult<Self> {
        match outcome {
            symrs::GeneralLimitOutcome::Certified(certified) => match certified.value {
                symrs::LimitValue::Finite(expression) => Ok(Self::finite(expression)),
                symrs::LimitValue::Infinite(sign) => Ok(Self::infinite(sign)),
                symrs::LimitValue::Divergent => Err(PyValueError::new_err("limit does not exist")),
            },
            symrs::GeneralLimitOutcome::NoApproach(_) => {
                Err(PyValueError::new_err("limit has no source-domain approach"))
            }
            symrs::GeneralLimitOutcome::Unknown => {
                Err(PyValueError::new_err("limit is undetermined"))
            }
            symrs::GeneralLimitOutcome::Unsupported => Err(PyValueError::new_err(
                "limit is outside the supported grammar",
            )),
            symrs::GeneralLimitOutcome::ResourceLimit => {
                Err(PyValueError::new_err("limit exceeded its resource budget"))
            }
        }
    }

    fn as_f64(&self) -> PyResult<f64> {
        match &self.inner {
            LimitOutcomeValue::Finite(expr) => {
                crate::core::assumptions::eval_real_sample(expr, BTreeMap::new())
            }
            LimitOutcomeValue::PositiveInfinity => Ok(f64::INFINITY),
            LimitOutcomeValue::NegativeInfinity => Ok(f64::NEG_INFINITY),
        }
    }
}

fn coerce_infinity_sign(other: &Bound<'_, PyAny>) -> Option<LimitSign> {
    if let Ok(value) = other.extract::<f64>() {
        if value.is_infinite() {
            return Some(if value.is_sign_positive() {
                LimitSign::Positive
            } else {
                LimitSign::Negative
            });
        }
        return None;
    }
    let type_name = other.get_type().name().ok()?;
    if type_name == "_Infinity" {
        let negative = other.getattr("negative").ok()?.extract::<bool>().ok()?;
        return Some(if negative {
            LimitSign::Negative
        } else {
            LimitSign::Positive
        });
    }
    None
}

#[pymethods]
impl PyLimitResult {
    /// Whether the certified limit is finite.
    #[getter]
    fn is_finite(&self) -> bool {
        matches!(self.inner, LimitOutcomeValue::Finite(_))
    }

    /// Whether the certified limit diverges to +oo or -oo.
    #[getter]
    fn is_infinite(&self) -> bool {
        !self.is_finite()
    }

    /// Whether the certified limit is +oo.
    #[getter]
    fn is_positive_infinity(&self) -> bool {
        matches!(self.inner, LimitOutcomeValue::PositiveInfinity)
    }

    /// Whether the certified limit is -oo.
    #[getter]
    fn is_negative_infinity(&self) -> bool {
        matches!(self.inner, LimitOutcomeValue::NegativeInfinity)
    }

    /// Sign of an infinite limit (+1 or -1), or None when finite.
    #[getter]
    fn sign(&self) -> Option<i32> {
        match self.inner {
            LimitOutcomeValue::Finite(_) => None,
            LimitOutcomeValue::PositiveInfinity => Some(1),
            LimitOutcomeValue::NegativeInfinity => Some(-1),
        }
    }

    /// Exact finite expression, raising ValueError if the limit is infinite.
    #[getter]
    fn value(&self) -> PyResult<PyExpr> {
        match &self.inner {
            LimitOutcomeValue::Finite(expr) => Ok(PyExpr::from_expr(expr.clone())),
            LimitOutcomeValue::PositiveInfinity => Err(PyValueError::new_err(
                "limit is +oo, not a finite expression",
            )),
            LimitOutcomeValue::NegativeInfinity => Err(PyValueError::new_err(
                "limit is -oo, not a finite expression",
            )),
        }
    }

    /// Exact finite expression, or None when the limit is infinite.
    #[getter]
    fn expr(&self) -> Option<PyExpr> {
        match &self.inner {
            LimitOutcomeValue::Finite(expr) => Some(PyExpr::from_expr(expr.clone())),
            LimitOutcomeValue::PositiveInfinity | LimitOutcomeValue::NegativeInfinity => None,
        }
    }

    /// Convert a constant finite limit or signed infinity to a Python float.
    fn __float__(&self) -> PyResult<f64> {
        self.as_f64()
    }

    /// Convert a constant finite limit or signed infinity to a Python float.
    fn to_float(&self) -> PyResult<f64> {
        self.as_f64()
    }

    fn __richcmp__<'py>(
        &self,
        py: Python<'py>,
        other: &Bound<'py, PyAny>,
        op: CompareOp,
    ) -> PyResult<Bound<'py, PyAny>> {
        match op {
            CompareOp::Eq | CompareOp::Ne => {
                let equal = if let Ok(rhs) = other.cast::<PyLimitResult>() {
                    self.inner == rhs.borrow().inner
                } else if let Some(sign) = coerce_infinity_sign(other) {
                    matches!(
                        (&self.inner, sign),
                        (LimitOutcomeValue::PositiveInfinity, LimitSign::Positive)
                            | (LimitOutcomeValue::NegativeInfinity, LimitSign::Negative)
                    )
                } else if let LimitOutcomeValue::Finite(lhs) = &self.inner {
                    if let Ok(rhs) = other.cast::<PyExpr>() {
                        *lhs == rhs.borrow().inner
                    } else if let Some(rhs) = PyExpr::try_coerce_expr(other)? {
                        *lhs == rhs
                    } else {
                        false
                    }
                } else {
                    false
                };
                let result = if matches!(op, CompareOp::Eq) {
                    equal
                } else {
                    !equal
                };
                Ok(PyBool::new(py, result).to_owned().into_any())
            }
            CompareOp::Lt | CompareOp::Le | CompareOp::Gt | CompareOp::Ge => {
                let lhs = match self.as_f64() {
                    Ok(v) => v,
                    Err(_) => return Ok(py.NotImplemented().into_bound(py)),
                };
                let rhs = if let Ok(other_lim) = other.cast::<PyLimitResult>() {
                    match other_lim.borrow().as_f64() {
                        Ok(v) => v,
                        Err(_) => return Ok(py.NotImplemented().into_bound(py)),
                    }
                } else if let Some(sign) = coerce_infinity_sign(other) {
                    match sign {
                        LimitSign::Positive => f64::INFINITY,
                        LimitSign::Negative => f64::NEG_INFINITY,
                    }
                } else if let Ok(v) = other.extract::<f64>() {
                    v
                } else {
                    return Ok(py.NotImplemented().into_bound(py));
                };
                let holds = match op {
                    CompareOp::Lt => lhs < rhs,
                    CompareOp::Le => lhs <= rhs,
                    CompareOp::Gt => lhs > rhs,
                    CompareOp::Ge => lhs >= rhs,
                    CompareOp::Eq | CompareOp::Ne => unreachable!(),
                };
                Ok(PyBool::new(py, holds).to_owned().into_any())
            }
        }
    }

    fn __str__(&self) -> String {
        match &self.inner {
            LimitOutcomeValue::Finite(expr) => expr.to_string(),
            LimitOutcomeValue::PositiveInfinity => "oo".to_owned(),
            LimitOutcomeValue::NegativeInfinity => "-oo".to_owned(),
        }
    }

    fn __repr__(&self) -> String {
        format!("LimitResult({})", self.__str__())
    }

    fn _repr_latex_(&self) -> String {
        match &self.inner {
            LimitOutcomeValue::Finite(expr) => inline_math(&latex(expr)),
            LimitOutcomeValue::PositiveInfinity => inline_math(r"+\infty"),
            LimitOutcomeValue::NegativeInfinity => inline_math(r"-\infty"),
        }
    }
}

/// Outcome of an opt-in conditional limit split over real parameters.
#[pyclass(frozen, name = "PiecewiseLimitResult", module = "symrs")]
#[derive(Clone, Debug)]
pub struct PyPiecewiseLimitResult {
    ordinary: Option<PyLimitResult>,
    branches: Vec<(Expr, String)>,
    default_value: Option<Expr>,
}

impl PyPiecewiseLimitResult {
    pub(crate) fn from_outcome(outcome: symrs::math::PiecewiseLimitOutcome) -> PyResult<Self> {
        match outcome {
            symrs::math::PiecewiseLimitOutcome::Ordinary(inner) => Ok(Self {
                ordinary: Some(PyLimitResult::from_outcome(*inner)?),
                branches: Vec::new(),
                default_value: None,
            }),
            symrs::math::PiecewiseLimitOutcome::Conditional(piecewise) => {
                let branches = piecewise
                    .branches()
                    .iter()
                    .map(|branch| (branch.value.clone(), format!("{:?}", branch.condition)))
                    .collect();
                Ok(Self {
                    ordinary: None,
                    branches,
                    default_value: piecewise.default().cloned(),
                })
            }
        }
    }
}

#[pymethods]
impl PyPiecewiseLimitResult {
    #[getter]
    fn is_conditional(&self) -> bool {
        self.ordinary.is_none()
    }

    #[getter]
    fn result(&self) -> Option<PyLimitResult> {
        self.ordinary.clone()
    }

    #[getter]
    fn branches(&self) -> Vec<(PyExpr, String)> {
        self.branches
            .iter()
            .map(|(value, condition)| (PyExpr::from_expr(value.clone()), condition.clone()))
            .collect()
    }

    #[getter]
    fn default(&self) -> Option<PyExpr> {
        self.default_value.clone().map(PyExpr::from_expr)
    }

    fn __str__(&self) -> String {
        if let Some(ordinary) = &self.ordinary {
            return ordinary.__str__();
        }
        let mut parts: Vec<String> = self
            .branches
            .iter()
            .map(|(val, cond)| format!("{val} if {cond}"))
            .collect();
        if let Some(def) = &self.default_value {
            parts.push(format!("{def} otherwise"));
        }
        format!("Piecewise({})", parts.join("; "))
    }

    fn __repr__(&self) -> String {
        format!("PiecewiseLimitResult({})", self.__str__())
    }

    fn _repr_latex_(&self) -> String {
        if let Some(ordinary) = &self.ordinary {
            return ordinary._repr_latex_();
        }
        let mut rows: Vec<String> = self
            .branches
            .iter()
            .map(|(val, cond)| {
                format!(
                    r"{} & \text{{{}}}",
                    latex(val),
                    crate::core::latex::escape_latex_text(cond)
                )
            })
            .collect();
        if let Some(def) = &self.default_value {
            rows.push(format!(r"{} & \text{{otherwise}}", latex(def)));
        }
        inline_math(&format!(
            r"\begin{{cases}}{}\end{{cases}}",
            rows.join(r" \\ ")
        ))
    }

    fn _repr_html_(&self) -> String {
        let mut rows: Vec<Vec<String>> = self
            .branches
            .iter()
            .map(|(val, cond)| vec![val.to_string(), cond.clone()])
            .collect();
        if let Some(def) = &self.default_value {
            rows.push(vec![def.to_string(), "otherwise".to_owned()]);
        } else if let Some(ordinary) = &self.ordinary {
            rows.push(vec![ordinary.__str__(), "unconditional".to_owned()]);
        }
        let table = crate::display::html::table(&["Value", "Condition"], &rows);
        format!(
            "<section class=\"symrs-card\" style=\"border:1px solid currentColor;border-inline-start:4px solid #0d9488;border-radius:6px;padding:.7em 1em;max-width:max-content;overflow-x:auto\"><strong>PiecewiseLimitResult</strong>{table}</section>"
        )
    }
}

fn outcome_status(outcome: &symrs::GeneralLimitOutcome) -> &'static str {
    match outcome {
        symrs::GeneralLimitOutcome::Certified(c) => match c.value {
            symrs::LimitValue::Finite(_) => "finite",
            symrs::LimitValue::Infinite(_) => "infinite",
            symrs::LimitValue::Divergent => "divergent",
        },
        symrs::GeneralLimitOutcome::NoApproach(_) => "no_approach",
        symrs::GeneralLimitOutcome::Unknown => "unknown",
        symrs::GeneralLimitOutcome::Unsupported => "unsupported",
        symrs::GeneralLimitOutcome::ResourceLimit => "resource_limit",
    }
}

/// Certified Cartesian real and imaginary limits along a single complex ray.
#[pyclass(frozen, name = "ComplexLimitResult", module = "symrs")]
#[derive(Clone, Debug)]
pub struct PyComplexLimitResult {
    real: Option<PyLimitResult>,
    imaginary: Option<PyLimitResult>,
    real_status: String,
    imaginary_status: String,
    finite_value: Option<Expr>,
}

impl PyComplexLimitResult {
    pub(crate) fn from_complex_limit(limit: symrs::math::ComplexLimit) -> Self {
        let finite_value = limit.finite_value();
        let real_status = outcome_status(&limit.real).to_owned();
        let imaginary_status = outcome_status(&limit.imaginary).to_owned();
        let real = PyLimitResult::from_outcome(limit.real).ok();
        let imaginary = PyLimitResult::from_outcome(limit.imaginary).ok();
        Self {
            real,
            imaginary,
            real_status,
            imaginary_status,
            finite_value,
        }
    }
}

#[pymethods]
impl PyComplexLimitResult {
    #[getter]
    fn real(&self) -> Option<PyLimitResult> {
        self.real.clone()
    }

    #[getter]
    fn imaginary(&self) -> Option<PyLimitResult> {
        self.imaginary.clone()
    }

    #[getter]
    fn real_status(&self) -> &str {
        &self.real_status
    }

    #[getter]
    fn imaginary_status(&self) -> &str {
        &self.imaginary_status
    }

    #[getter]
    fn is_finite(&self) -> bool {
        self.finite_value.is_some()
    }

    #[getter]
    fn value(&self) -> PyResult<PyExpr> {
        self.finite_value
            .clone()
            .map(PyExpr::from_expr)
            .ok_or_else(|| PyValueError::new_err("complex ray limit is not finite"))
    }

    #[getter]
    fn expr(&self) -> Option<PyExpr> {
        self.finite_value.clone().map(PyExpr::from_expr)
    }

    fn __str__(&self) -> String {
        if let Some(expr) = &self.finite_value {
            return expr.to_string();
        }
        format!(
            "(re: {}, im: {})",
            self.real
                .as_ref()
                .map_or_else(|| self.real_status.clone(), PyLimitResult::__str__),
            self.imaginary
                .as_ref()
                .map_or_else(|| self.imaginary_status.clone(), PyLimitResult::__str__)
        )
    }

    fn __repr__(&self) -> String {
        format!("ComplexLimitResult({})", self.__str__())
    }

    fn _repr_latex_(&self) -> String {
        if let Some(expr) = &self.finite_value {
            return inline_math(&latex(expr));
        }
        inline_math(&crate::core::latex::escape_latex_text(&self.__str__()))
    }

    fn _repr_html_(&self) -> String {
        let rows = vec![
            vec![
                "Real".to_owned(),
                self.real_status.clone(),
                self.real
                    .as_ref()
                    .map_or_else(|| "—".to_owned(), PyLimitResult::__str__),
            ],
            vec![
                "Imaginary".to_owned(),
                self.imaginary_status.clone(),
                self.imaginary
                    .as_ref()
                    .map_or_else(|| "—".to_owned(), PyLimitResult::__str__),
            ],
        ];
        let table = crate::display::html::table(&["Component", "Status", "Limit"], &rows);
        format!(
            "<section class=\"symrs-card\" style=\"border:1px solid currentColor;border-inline-start:4px solid #0d9488;border-radius:6px;padding:.7em 1em;max-width:max-content;overflow-x:auto\"><strong>ComplexLimitResult</strong>{table}</section>"
        )
    }
}
