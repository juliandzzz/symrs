//! Abstract indices and classical Lie-group color algebra.

use num_bigint::BigInt;
use num_traits::One;
use pyo3::basic::CompareOp;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs::ExprView;
use symrs_hep::color::ColorFactor;
use symrs_hep::{ColorExpr, Dimensions, GaugeGroup, Index, IndexPosition, IndexSpace};
use symrs_hep::{c_a as color_c_a, c_f as color_c_f, t_f as color_t_f};

use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex, split_sign, symbol_latex};

fn value_error(error: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(error.to_string())
}

/// A typed abstract index usable by the color constructors.
#[pyclass(frozen, name = "Index", module = "symrs.hep")]
#[derive(Clone)]
pub struct PyIndex {
    pub(crate) inner: Index,
}

#[pymethods]
impl PyIndex {
    #[new]
    fn new(space: &str, label: &str) -> PyResult<Self> {
        let space = parse_index_space(space)?;
        Ok(Self {
            inner: Index::up(space, label),
        })
    }

    /// Creates a physical four-dimensional Lorentz index.
    #[staticmethod]
    #[pyo3(signature = (label, position = "up"))]
    fn lorentz4(label: &str, position: &str) -> PyResult<Self> {
        Ok(Self {
            inner: Index::new(IndexSpace::Lorentz4, label, parse_position(position)?),
        })
    }

    /// Creates a Lorentz index in the evanescent complement.
    #[staticmethod]
    #[pyo3(signature = (label, position = "up"))]
    fn lorentz_eps(label: &str, position: &str) -> PyResult<Self> {
        Ok(Self {
            inner: Index::new(IndexSpace::LorentzEps, label, parse_position(position)?),
        })
    }

    #[getter]
    fn space(&self) -> String {
        self.inner.space().name().to_owned()
    }

    #[getter]
    fn label(&self) -> String {
        self.inner.label().name().to_owned()
    }

    fn __str__(&self) -> String {
        format!(
            "{}_{}",
            self.inner.space().name(),
            self.inner.label().name()
        )
    }

    fn __repr__(&self) -> String {
        format!("Index({}, {})", self.space(), self.label())
    }
}

fn color_index(value: &Bound<'_, PyAny>, default: IndexSpace) -> PyResult<Index> {
    if let Ok(index) = value.cast::<PyIndex>() {
        return Ok(index.borrow().inner.clone());
    }
    if let Ok(label) = value.extract::<String>() {
        return Ok(Index::up(default, label));
    }
    let (space, label) = value
        .extract::<(String, String)>()
        .map_err(|_| PyValueError::new_err("expected an index label or (space, label)"))?;
    Ok(Index::up(parse_index_space(&space)?, label))
}

pub(super) fn parse_index_space(space: &str) -> PyResult<IndexSpace> {
    match space {
        "lorentz" | "Lorentz" => Ok(IndexSpace::Lorentz),
        "lorentz4" => Ok(IndexSpace::Lorentz4),
        "lorentz_eps" => Ok(IndexSpace::LorentzEps),
        "adjoint" | "color_adj" => Ok(IndexSpace::ColorAdj),
        "fundamental" | "fund" | "color_fund" => Ok(IndexSpace::ColorFund),
        "spinor" => Ok(IndexSpace::Spinor),
        _ => Err(PyValueError::new_err(format!(
            "unknown index space {space:?}"
        ))),
    }
}

pub(super) fn parse_position(position: &str) -> PyResult<IndexPosition> {
    match position {
        "up" | "upper" => Ok(IndexPosition::Upper),
        "down" | "lower" => Ok(IndexPosition::Lower),
        _ => Err(PyValueError::new_err(format!(
            "unknown index position {position:?}"
        ))),
    }
}

/// A classical gauge group with a fixed or symbolic defining dimension.
#[pyclass(frozen, name = "GaugeGroup", module = "symrs.hep")]
pub struct PyGaugeGroup {
    inner: GaugeGroup,
}

impl PyGaugeGroup {
    pub(super) fn as_group(&self) -> &GaugeGroup {
        &self.inner
    }
}

#[pymethods]
impl PyGaugeGroup {
    /// Constructs SU(N).
    #[staticmethod]
    fn su(n: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            inner: GaugeGroup::Su(defining_dimension(n, false)?),
        })
    }

    /// Constructs SO(N).
    #[staticmethod]
    fn so(n: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            inner: GaugeGroup::So(defining_dimension(n, false)?),
        })
    }

    /// Constructs Sp(N), where N is the even defining dimension, not the rank.
    #[staticmethod]
    fn sp(n: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self {
            inner: GaugeGroup::Sp(defining_dimension(n, true)?),
        })
    }

    fn t_f(&self) -> PyExpr {
        PyExpr::from_expr(self.inner.t_f())
    }

    fn c_f(&self) -> PyExpr {
        PyExpr::from_expr(self.inner.c_f())
    }

    fn c_a(&self) -> PyExpr {
        PyExpr::from_expr(self.inner.c_a())
    }

    fn dim_fund(&self) -> PyExpr {
        PyExpr::from_expr(self.inner.dim_fund())
    }

    fn dim_adj(&self) -> PyExpr {
        PyExpr::from_expr(self.inner.dim_adj())
    }
}

fn defining_dimension(value: &Bound<'_, PyAny>, even: bool) -> PyResult<crate::core::Expr> {
    let dimension = match value.extract::<String>() {
        Ok(symbol) => crate::core::Expr::symbol(symbol),
        Err(_) => PyExpr::coerce_expr(value)?,
    };
    if let Some(n) = dimension.as_rational()
        && (!n.is_integer() || n.numer() < &BigInt::from(2) || (even && n.numer().bit(0)))
    {
        let requirement = if even {
            "an even integer"
        } else {
            "an integer"
        };
        return Err(PyValueError::new_err(format!(
            "the defining dimension must be {requirement} at least 2, got {dimension}"
        )));
    }
    Ok(dimension)
}

/// An exact color expression with its dimension context.
#[pyclass(frozen, name = "Color", module = "symrs.hep")]
#[derive(Clone)]
pub struct PyColor {
    pub(crate) inner: ColorExpr,
    group: Option<GaugeGroup>,
}

impl PyColor {
    fn compatible_group(&self, group: Option<&GaugeGroup>) -> PyResult<Option<GaugeGroup>> {
        if let (Some(left), Some(right)) = (&self.group, group)
            && left != right
        {
            return Err(PyValueError::new_err(
                "cannot combine different gauge groups",
            ));
        }
        Ok(self.group.as_ref().or(group).cloned())
    }

    fn contracted(&self) -> PyResult<ColorExpr> {
        match &self.group {
            Some(group) => self.inner.contract_with_group(group).map_err(value_error),
            None => self
                .inner
                .contract(&Dimensions::symbolic())
                .map_err(value_error),
        }
    }
}

#[pymethods]
impl PyColor {
    /// A generator matrix T^a_{ij}.
    #[staticmethod]
    fn generator(
        adjoint: &Bound<'_, PyAny>,
        row: &Bound<'_, PyAny>,
        col: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let adjoint = color_index(adjoint, IndexSpace::ColorAdj)?;
        let row = color_index(row, IndexSpace::ColorFund)?;
        let col = color_index(col, IndexSpace::ColorFund)?;
        Ok(Self {
            inner: ColorExpr::generator(adjoint, row, col).map_err(value_error)?,
            group: None,
        })
    }

    /// The antisymmetric structure constant f^{abc}.
    #[staticmethod]
    fn structure_constant(
        first: &Bound<'_, PyAny>,
        second: &Bound<'_, PyAny>,
        third: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let first = color_index(first, IndexSpace::ColorAdj)?;
        let second = color_index(second, IndexSpace::ColorAdj)?;
        let third = color_index(third, IndexSpace::ColorAdj)?;
        Ok(Self {
            inner: ColorExpr::structure_constant(first, second, third).map_err(value_error)?,
            group: None,
        })
    }

    /// A trace of adjoint generators.
    #[staticmethod]
    fn trace(indices: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mut labels = Vec::new();
        for index in indices.try_iter()? {
            labels.push(color_index(&index?, IndexSpace::ColorAdj)?);
        }
        Ok(Self {
            inner: ColorExpr::trace(labels).map_err(value_error)?,
            group: None,
        })
    }

    /// A Kronecker delta in the given representation.
    #[staticmethod]
    fn delta(space: &str, left: &Bound<'_, PyAny>, right: &Bound<'_, PyAny>) -> PyResult<Self> {
        let space = match space {
            "adjoint" | "color_adj" => IndexSpace::ColorAdj,
            "fundamental" | "fund" => IndexSpace::ColorFund,
            "lorentz" => IndexSpace::Lorentz,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown index space {other:?}"
                )));
            }
        };
        let left = color_index(left, space)?;
        let right = color_index(right, space)?;
        Ok(Self {
            inner: ColorExpr::delta(space, left, right).map_err(value_error)?,
            group: None,
        })
    }

    /// Contracts every repeated adjoint or fundamental index.
    fn contract(&self, py: Python<'_>) -> PyResult<Self> {
        let inner = py.detach(|| self.contracted())?;
        Ok(Self {
            inner,
            group: self.group.clone(),
        })
    }

    /// Contracts the color expression using an explicit classical gauge group.
    fn contract_with_group(&self, py: Python<'_>, group: &PyGaugeGroup) -> PyResult<Self> {
        let selected = group.as_group();
        let group = self.compatible_group(Some(selected))?;
        let inner = py
            .detach(|| self.inner.contract_with_group(selected))
            .map_err(value_error)?;
        Ok(Self { inner, group })
    }

    /// Exact scalar value when no free index remains.
    fn scalar_value(&self, py: Python<'_>) -> PyResult<PyExpr> {
        let contracted = py.detach(|| self.contracted())?;
        contracted
            .scalar_value()
            .map(PyExpr::from_expr)
            .ok_or_else(|| PyValueError::new_err("color expression has free indices"))
    }

    /// Exact expression for the color factor.
    fn to_expr(&self) -> PyExpr {
        PyExpr::from_expr(self.inner.to_expr())
    }

    fn is_zero(&self) -> bool {
        self.inner.is_zero()
    }

    fn __add__(&self, other: &PyColor) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.add(&other.inner),
            group: self.compatible_group(other.group.as_ref())?,
        })
    }

    fn __mul__(&self, other: &PyColor) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.mul(&other.inner),
            group: self.compatible_group(other.group.as_ref())?,
        })
    }

    fn __str__(&self) -> String {
        self.inner.to_string()
    }

    fn __repr__(&self) -> String {
        format!("Color({})", self.inner)
    }

    fn _repr_latex_(&self) -> String {
        let mut body = String::new();
        let terms = self
            .inner
            .terms()
            .filter(|(coefficient, _)| !coefficient.is_zero());
        for (index, (coefficient, factors)) in terms.enumerate() {
            let (mut negative, magnitude) = split_sign(coefficient);
            for factor in factors {
                negative ^= matches!(factor, ColorFactor::StructureConstant { sign: -1, .. });
            }
            body.push_str(match (index, negative) {
                (0, false) => "",
                (0, true) => "-",
                (_, false) => " + ",
                (_, true) => " - ",
            });
            let magnitude_view = magnitude.view();
            if factors.is_empty() || !matches!(magnitude_view, ExprView::Rational(r) if r.is_one())
            {
                let rendered = latex(&magnitude);
                if !factors.is_empty() && matches!(magnitude_view, ExprView::Add(_)) {
                    body.push_str(&format!(r"\left({rendered}\right)"));
                } else {
                    body.push_str(&rendered);
                }
                if !factors.is_empty() {
                    body.push(' ');
                }
            }
            for factor in factors {
                body.push_str(&color_factor_latex(factor));
            }
        }
        inline_math(if body.is_empty() { "0" } else { &body })
    }

    fn __richcmp__(&self, other: &Bound<'_, PyAny>, op: CompareOp) -> bool {
        let equal = match other.cast::<PyColor>() {
            Ok(other) => self.inner.to_expr() == other.borrow().inner.to_expr(),
            Err(_) => PyExpr::coerce_expr(other)
                .map(|other| self.inner.to_expr() == other)
                .unwrap_or(false),
        };
        match op {
            CompareOp::Eq => equal,
            CompareOp::Ne => !equal,
            _ => false,
        }
    }
}

fn color_factor_latex(factor: &ColorFactor) -> String {
    let label = |index: &Index| symbol_latex(index.label().name());
    match factor {
        ColorFactor::Generator { adjoint, row, col } => {
            format!(
                "T^{{{}}}_{{{}}}{{}}^{{{}}}",
                label(adjoint),
                label(row),
                label(col)
            )
        }
        ColorFactor::StructureConstant {
            indices: [a, b, c], ..
        } => {
            format!("f^{{{},{},{}}}", label(a), label(b), label(c))
        }
        ColorFactor::Delta { left, right } => format!(
            r"\delta^{{\mathrm{{{}}}}}_{{{},{}}}",
            left.space().name(),
            label(left),
            label(right),
        ),
        ColorFactor::Trace { adjoints } => {
            let generators = if adjoints.is_empty() {
                r"\mathbf{1}".to_owned()
            } else {
                adjoints
                    .iter()
                    .map(|index| format!("T^{{{}}}", label(index)))
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            format!(r"\operatorname{{tr}}\left({generators}\right)")
        }
        ColorFactor::Omega { left, right } => {
            format!(r"\Omega_{{{},{}}}", label(left), label(right))
        }
    }
}

/// Quadratic Casimir normalization T_F.
#[pyfunction]
pub fn t_f() -> PyExpr {
    PyExpr::from_expr(color_t_f())
}

/// Fundamental quadratic Casimir C_F.
#[pyfunction]
pub fn c_f() -> PyExpr {
    PyExpr::from_expr(color_c_f())
}

/// Adjoint quadratic Casimir C_A.
#[pyfunction]
pub fn c_a() -> PyExpr {
    PyExpr::from_expr(color_c_a())
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyColor>()?;
    module.add_class::<PyIndex>()?;
    module.add_class::<PyGaugeGroup>()?;
    module.add_function(wrap_pyfunction!(t_f, module)?)?;
    module.add_function(wrap_pyfunction!(c_f, module)?)?;
    module.add_function(wrap_pyfunction!(c_a, module)?)?;
    Ok(())
}
