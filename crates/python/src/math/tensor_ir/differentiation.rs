//! Matrix-free products, factored derivatives and Jacobian scheduling.

use pyo3::prelude::*;
use symrs::tensor_ir::{self, ContractionCost, PrimalCost, TensorExpr};

use crate::core::latex::inline_math;
use crate::display::html;
use crate::support::symrs_error;

use super::PyTensorExpr;
use super::dimension::{PyDimension, Sizes, dimension_latex, dimension_text};

/// Dense multiply-add estimate and step counts for a Jacobian elimination order.
#[pyclass(frozen, eq, name = "ContractionCost", module = "symrs.tensor_ir")]
#[derive(Eq, PartialEq)]
pub(super) struct PyContractionCost(ContractionCost);

#[pymethods]
impl PyContractionCost {
    #[getter]
    fn work(&self) -> u128 {
        self.0.work
    }

    #[getter]
    fn forward_steps(&self) -> usize {
        self.0.forward_steps
    }

    #[getter]
    fn reverse_steps(&self) -> usize {
        self.0.reverse_steps
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Jacobian contraction",
            "Dense cost estimate",
            &[
                ("Multiply-adds", self.work().to_string()),
                ("Forward steps", self.forward_steps().to_string()),
                ("Reverse steps", self.reverse_steps().to_string()),
            ],
        )
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"W = {},quad (n_f, n_r) = ({}, {})",
            self.work(),
            self.forward_steps(),
            self.reverse_steps()
        ))
    }
}

/// Symbolic FLOP and peak live scratch estimate for primal contractions.
#[pyclass(frozen, eq, name = "PrimalCost", module = "symrs.tensor_ir")]
#[derive(Eq, PartialEq)]
pub(super) struct PyPrimalCost(PrimalCost);

#[pymethods]
impl PyPrimalCost {
    #[getter]
    fn flops(&self) -> Option<PyDimension> {
        self.0.flops.clone().map(PyDimension)
    }

    #[getter]
    fn peak_scratch(&self) -> Vec<PyDimension> {
        self.0
            .peak_scratch
            .iter()
            .cloned()
            .map(PyDimension)
            .collect()
    }

    /// Bind symbolic sizes and return `(flops, peak_scratch_elements)`.
    fn realize(&self, py: Python<'_>, sizes: Sizes) -> PyResult<(usize, usize)> {
        py.detach(|| self.0.realize(&sizes)).map_err(symrs_error)
    }

    fn __repr__(&self) -> String {
        let flops = self
            .0
            .flops
            .as_ref()
            .map_or_else(|| "0".to_owned(), dimension_text);
        let scratch = if self.0.peak_scratch.is_empty() {
            "0".to_owned()
        } else {
            self.0
                .peak_scratch
                .iter()
                .map(dimension_text)
                .collect::<Vec<_>>()
                .join(", ")
        };
        format!("PrimalCost(flops={flops}, peak_scratch=[{scratch}])")
    }

    fn _repr_html_(&self) -> String {
        let flops = self
            .0
            .flops
            .as_ref()
            .map_or_else(|| "0".to_owned(), dimension_text);
        let scratch = if self.0.peak_scratch.is_empty() {
            "0".to_owned()
        } else {
            self.0
                .peak_scratch
                .iter()
                .map(dimension_text)
                .collect::<Vec<_>>()
                .join(", ")
        };
        html::card(
            "Primal contraction cost",
            "Greedy binary schedule",
            &[("FLOPs", flops), ("Peak scratch", scratch)],
        )
    }

    fn _repr_latex_(&self) -> String {
        let flops = self
            .0
            .flops
            .as_ref()
            .map_or_else(|| "0".to_owned(), dimension_latex);
        let scratch = if self.0.peak_scratch.is_empty() {
            "0".to_owned()
        } else if self.0.peak_scratch.len() == 1 {
            dimension_latex(&self.0.peak_scratch[0])
        } else {
            format!(
                r"\max\{{{}\}}",
                self.0
                    .peak_scratch
                    .iter()
                    .map(dimension_latex)
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        };
        inline_math(&format!(
            r"\mathrm{{FLOPs}} = {flops},\quad \mathrm{{scratch}} = {scratch}"
        ))
    }
}

#[pymethods]
impl PyTensorExpr {
    fn gradient(&self, py: Python<'_>, var: &Self) -> PyResult<Self> {
        Self::build(py, || self.0.gradient(&var.0))
    }

    fn jacobian(&self, py: Python<'_>, var: &Self) -> PyResult<Self> {
        Self::build(py, || self.0.jacobian(&var.0))
    }

    fn hessian(&self, py: Python<'_>, var: &Self) -> PyResult<Self> {
        Self::build(py, || self.0.hessian(&var.0))
    }

    fn gauss_newton(&self, py: Python<'_>, var: &Self) -> PyResult<Self> {
        Self::build(py, || self.0.gauss_newton(&var.0))
    }

    fn jvp(&self, py: Python<'_>, var: &Self, direction: &Self) -> PyResult<Self> {
        Self::build(py, || self.0.jvp(&var.0, &direction.0))
    }

    fn vjp(&self, py: Python<'_>, var: &Self, seed: &Self) -> PyResult<Self> {
        Self::build(py, || self.0.vjp(&var.0, &seed.0))
    }

    fn hvp(&self, py: Python<'_>, var: &Self, direction: &Self) -> PyResult<Self> {
        Self::build(py, || self.0.hvp(&var.0, &direction.0))
    }

    fn gauss_newton_product(&self, py: Python<'_>, var: &Self, direction: &Self) -> PyResult<Self> {
        Self::build(py, || self.0.gauss_newton_product(&var.0, &direction.0))
    }

    #[pyo3(signature = (var, sizes=None))]
    fn cross_country(
        &self,
        py: Python<'_>,
        var: &Self,
        sizes: Option<Sizes>,
    ) -> PyResult<(Self, PyContractionCost)> {
        self.schedule(py, var, sizes, TensorExpr::cross_country)
    }

    #[pyo3(signature = (var, sizes=None))]
    fn forward_jacobian(
        &self,
        py: Python<'_>,
        var: &Self,
        sizes: Option<Sizes>,
    ) -> PyResult<(Self, PyContractionCost)> {
        self.schedule(py, var, sizes, TensorExpr::forward_jacobian)
    }

    #[pyo3(signature = (var, sizes=None))]
    fn reverse_jacobian(
        &self,
        py: Python<'_>,
        var: &Self,
        sizes: Option<Sizes>,
    ) -> PyResult<(Self, PyContractionCost)> {
        self.schedule(py, var, sizes, TensorExpr::reverse_jacobian)
    }

    /// Cost primal Einstein contractions and peak live scratch without AD.
    fn primal_cost(&self, py: Python<'_>) -> PyResult<PyPrimalCost> {
        py.detach(|| self.0.primal_cost())
            .map(PyPrimalCost)
            .map_err(symrs_error)
    }
}

impl PyTensorExpr {
    fn schedule(
        &self,
        py: Python<'_>,
        var: &Self,
        sizes: Option<Sizes>,
        plan: fn(
            &TensorExpr,
            &TensorExpr,
            &Sizes,
        ) -> tensor_ir::Result<(TensorExpr, ContractionCost)>,
    ) -> PyResult<(Self, PyContractionCost)> {
        py.detach(|| plan(&self.0, &var.0, &sizes.unwrap_or_default()))
            .map(|(jacobian, cost)| (Self(jacobian), PyContractionCost(cost)))
            .map_err(symrs_error)
    }
}
