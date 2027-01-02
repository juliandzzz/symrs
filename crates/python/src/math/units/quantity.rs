//! Multiplicative units and dimension-checked scalar quantities.

use num_bigint::BigInt;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use symrs::units::{Quantity, Unit};

use super::dimension::PyDimension;
use crate::coerce::{ExprRational, Scalar};
use crate::core::PyExpr;
use crate::core::latex::{escape_latex_text, inline_math, latex};
use crate::support::symrs_error;

/// Named multiplicative unit with a provably positive scale relative to SI.
#[pyclass(frozen, eq, hash, name = "Unit", module = "symrs.units")]
#[derive(Eq, PartialEq, Hash)]
pub(super) struct PyUnit(Unit);

#[pymethods]
impl PyUnit {
    #[new]
    #[pyo3(signature = (symbol, dimension, scale_numerator=BigInt::from(1), scale_denominator=BigInt::from(1)), text_signature="(symbol, dimension, scale_numerator=1, scale_denominator=1)")]
    fn new(
        symbol: &str,
        dimension: PyDimension,
        scale_numerator: BigInt,
        scale_denominator: BigInt,
    ) -> PyResult<Self> {
        Unit::new(symbol, dimension.0, scale_numerator, scale_denominator)
            .map(Self)
            .map_err(symrs_error)
    }

    /// Use a symbolic scale such as pi/180 for degrees relative to radians.
    #[staticmethod]
    fn from_expr(
        py: Python<'_>,
        symbol: &str,
        dimension: PyDimension,
        scale: Scalar,
    ) -> PyResult<Self> {
        py.detach(|| Unit::from_expr(symbol, dimension.0, scale.0))
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn symbol(&self) -> &str {
        self.0.symbol()
    }

    #[getter]
    fn dimension(&self) -> PyDimension {
        PyDimension(self.0.dimension())
    }

    #[getter]
    fn scale(&self) -> PyExpr {
        PyExpr::from_expr(self.0.scale().clone())
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\mathrm{{{}}} = {}",
            escape_latex_text(self.symbol()),
            si_latex(self.0.scale(), self.dimension())
        ))
    }
}

/// An exact scalar in coherent SI, carrying its physical dimension.
#[pyclass(frozen, eq, name = "Quantity", module = "symrs.units")]
#[derive(Eq, PartialEq)]
pub(super) struct PyQuantity(pub(super) Quantity);

#[pymethods]
impl PyQuantity {
    #[new]
    fn new(value: Scalar, unit: &PyUnit) -> Self {
        Self(Quantity::from_unit(value.0, &unit.0))
    }

    #[staticmethod]
    fn from_unit(value: Scalar, unit: &PyUnit) -> Self {
        Self::new(value, unit)
    }

    #[staticmethod]
    fn from_si(value: Scalar, dimension: PyDimension) -> Self {
        Self(Quantity::from_si(value.0, dimension.0))
    }

    #[getter]
    fn si_value(&self) -> PyExpr {
        PyExpr::from_expr(self.0.si_value().clone())
    }

    #[getter]
    fn dimension(&self) -> PyDimension {
        PyDimension(self.0.dimension())
    }

    fn in_unit(&self, unit: &PyUnit) -> PyResult<PyExpr> {
        self.0
            .in_unit(&unit.0)
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn __add__(&self, other: &Self) -> PyResult<Self> {
        self.0.add(&other.0).map(Self).map_err(symrs_error)
    }

    fn __sub__(&self, other: &Self) -> PyResult<Self> {
        self.0.subtract(&other.0).map(Self).map_err(symrs_error)
    }

    fn __mul__(&self, other: &Self) -> PyResult<Self> {
        self.0.multiply(&other.0).map(Self).map_err(symrs_error)
    }

    fn __truediv__(&self, other: &Self) -> PyResult<Self> {
        self.0.divide(&other.0).map(Self).map_err(symrs_error)
    }

    fn __pow__(
        &self,
        py: Python<'_>,
        exponent: ExprRational,
        modulo: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if modulo.is_some() {
            return Err(PyTypeError::new_err(
                "quantities do not support modular powers",
            ));
        }
        py.detach(|| self.0.pow_rational(exponent.0))
            .map(Self)
            .map_err(symrs_error)
    }

    fn sin(&self) -> PyResult<Self> {
        self.0.sin().map(Self).map_err(symrs_error)
    }

    fn cos(&self) -> PyResult<Self> {
        self.0.cos().map(Self).map_err(symrs_error)
    }

    fn exp(&self) -> PyResult<Self> {
        self.0.exp().map(Self).map_err(symrs_error)
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&si_latex(self.0.si_value(), self.dimension()))
    }
}

fn si_latex(value: &symrs::Expr, dimension: PyDimension) -> String {
    let scalar = latex(value);
    if dimension.0 == symrs::units::Dimension::dimensionless() {
        return scalar;
    }
    let unit = dimension.render(true);
    if matches!(value.view(), symrs::ExprView::Add(_)) {
        format!(r"\left({scalar}\right)\,{unit}")
    } else {
        format!(r"{scalar}\,{unit}")
    }
}
