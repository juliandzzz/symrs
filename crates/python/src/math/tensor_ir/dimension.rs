//! Shared positive extent algebra for tensor and matrix expressions.

use std::collections::BTreeMap;
use std::num::NonZeroUsize;

use num_traits::One;
use pyo3::Borrowed;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyString;
use symrs::tensor_ir::DimExpr;

use crate::core::latex::{inline_math, symbol_latex};
use crate::display::html;
use crate::support::symrs_error;

pub(super) type Sizes = BTreeMap<String, NonZeroUsize>;

/// A positive polynomial in symbolic sizes; names are shared with ml.dims.
#[pyclass(frozen, eq, hash, name = "DimExpr", module = "symrs.tensor_ir")]
#[derive(PartialEq, Eq, Hash)]
pub(crate) struct PyDimension(pub(crate) DimExpr);

#[pymethods]
impl PyDimension {
    #[new]
    fn new(value: Extent) -> Self {
        Self(value.0)
    }

    #[staticmethod]
    fn known(size: usize) -> PyResult<Self> {
        Ok(Self(DimExpr::known(positive_extent(size)?)))
    }

    #[staticmethod]
    fn one() -> Self {
        Self(DimExpr::one())
    }

    #[staticmethod]
    fn named(name: String) -> Self {
        Self(DimExpr::named(name))
    }

    fn plus(&self, rhs: Extent) -> Self {
        Self(self.0.plus(&rhs.0))
    }

    fn product(&self, py: Python<'_>, rhs: Extent) -> Self {
        py.detach(|| Self(self.0.product(&rhs.0)))
    }

    fn __add__(&self, rhs: Extent) -> Self {
        self.plus(rhs)
    }

    fn __radd__(&self, lhs: Extent) -> Self {
        self.plus(lhs)
    }

    fn __mul__(&self, py: Python<'_>, rhs: Extent) -> Self {
        self.product(py, rhs)
    }

    fn __rmul__(&self, py: Python<'_>, lhs: Extent) -> Self {
        self.product(py, lhs)
    }

    fn realize(&self, py: Python<'_>, sizes: Sizes) -> PyResult<usize> {
        py.detach(|| self.0.realize(&sizes)).map_err(symrs_error)
    }

    fn __repr__(&self) -> String {
        dimension_text(&self.0)
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&dimension_latex(&self.0))
    }

    fn _repr_html_(&self) -> String {
        html::card("Dimension", "Positive extent", &[("Size", self.__repr__())])
    }
}

pub(super) struct Extent(pub(super) DimExpr);

impl<'a, 'py> FromPyObject<'a, 'py> for Extent {
    type Error = PyErr;

    fn extract(value: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(dim) = value.cast::<PyDimension>() {
            return Ok(Self(dim.get().0.clone()));
        }
        if value.is_instance_of::<PyString>() {
            return Ok(Self(DimExpr::named(value.extract::<String>()?)));
        }
        Ok(Self(DimExpr::known(positive_extent(value.extract()?)?)))
    }
}

pub(super) fn dimensions(axes: Vec<Extent>) -> Vec<DimExpr> {
    axes.into_iter().map(|extent| extent.0).collect()
}

pub(crate) fn positive_extent(size: usize) -> PyResult<NonZeroUsize> {
    NonZeroUsize::new(size).ok_or_else(|| PyValueError::new_err("dimension size must be positive"))
}

pub(crate) fn dimension_latex(dimension: &DimExpr) -> String {
    render(dimension, symbol_latex, r",")
}

pub(super) fn dimension_text(dimension: &DimExpr) -> String {
    render(dimension, str::to_owned, "*")
}

fn render(dimension: &DimExpr, name: fn(&str) -> String, joiner: &str) -> String {
    dimension
        .terms()
        .map(|(fixed, factors)| {
            if factors.len() == 0 {
                return fixed.to_string();
            }
            let factors = factors.map(name).collect::<Vec<_>>().join(joiner);
            if fixed.is_one() {
                factors
            } else {
                format!("{fixed}{joiner}{factors}")
            }
        })
        .collect::<Vec<_>>()
        .join(" + ")
}
