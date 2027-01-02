//! Exact Fornberg stencils and binary64 sample kernels.

use num_traits::{ToPrimitive, Zero};
use pyo3::prelude::*;
use pyo3::types::PySequenceMethods;
use symrs::discretize::stencil::{
    FiniteDifferenceWeights, MAX_STENCIL_NODES, StencilError, TaylorCertificate,
};
use symrs::math::{emit_optimized_c, emit_optimized_rust, optimize_for_evaluation_with_variables};
use symrs::{Expr, Symbol};

use super::{KernelTarget, sequence};
use crate::coerce as exact;
use crate::core::latex::{bmatrix, inline_math, rational_latex};
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyFiniteDifferenceStencil>()?;
    module.add_function(wrap_pyfunction!(fd_stencil, module)?)
}

/// An exact one-dimensional stencil on arbitrary distinct nodes.
#[pyclass(
    frozen,
    name = "FiniteDifferenceStencil",
    module = "symrs.pde_discretize"
)]
struct PyFiniteDifferenceStencil {
    weights: FiniteDifferenceWeights,
    certificate: TaylorCertificate,
}

#[pymethods]
impl PyFiniteDifferenceStencil {
    fn _repr_latex_(&self) -> String {
        let terms = bmatrix(
            self.weights
                .terms()
                .map(|(offset, weight)| [rational_latex(offset), rational_latex(weight)]),
        );
        inline_math(&format!(r"\text{{Offset, weight}}\quad {terms}"))
    }

    fn _repr_html_(&self) -> String {
        let rows = self
            .weights
            .terms()
            .map(|(offset, weight)| vec![offset.to_string(), weight.to_string()])
            .collect::<Vec<_>>();
        let truncation = self
            .certificate
            .order()
            .map_or_else(|| "Exact evaluation".to_owned(), |order| order.to_string());
        let summary = html::card(
            "Finite-difference stencil",
            "Exact rational weights",
            &[("Truncation order", truncation)],
        );
        format!("{summary}{}", html::table(&["Offset", "Weight"], &rows))
    }

    /// Node offsets relative to the expansion point, in the supplied order.
    #[getter]
    fn offsets(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        self.weights
            .terms()
            .map(|(offset, _)| exact::fraction(py, offset))
            .collect()
    }

    /// Exact weights in the supplied node order.
    #[getter]
    fn weights(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        self.weights
            .terms()
            .map(|(_, weight)| exact::fraction(py, weight))
            .collect()
    }

    /// Order of the leading error under rescaling of the node offsets.
    /// `None` denotes exact evaluation on a supplied node.
    #[getter]
    fn truncation_order(&self) -> Option<usize> {
        self.certificate.order()
    }

    /// A `(derivative degree, coefficient)` pair for the leading error, or `None`.
    #[getter]
    fn leading_error(&self, py: Python<'_>) -> PyResult<Option<(usize, Py<PyAny>)>> {
        self.certificate
            .leading_terms()
            .first()
            .map(|term| Ok((term.powers()[0], exact::fraction(py, term.coefficient())?)))
            .transpose()
    }

    /// The exact coefficient of the Taylor derivative of the given degree.
    fn taylor_coefficient(&self, py: Python<'_>, degree: usize) -> PyResult<Py<PyAny>> {
        let value = py
            .detach(|| self.weights.taylor_coefficient(degree))
            .map_err(symrs_error)?;
        exact::fraction(py, &value)
    }

    /// Emit `symrs_apply_stencil(x0, x1, ...)`, accepting one binary64 sample
    /// per supplied node in order and returning the stencil approximation.
    fn emit_kernel(&self, py: Python<'_>, target: &str) -> PyResult<String> {
        let target = KernelTarget::parse(target)?;
        py.detach(|| emit_kernel(&self.weights, target))
            .map_err(symrs_error)
    }
}

#[pyfunction]
fn fd_stencil(
    py: Python<'_>,
    nodes: &Bound<'_, PyAny>,
    derivative: usize,
    at: &Bound<'_, PyAny>,
) -> PyResult<PyFiniteDifferenceStencil> {
    let nodes = sequence(nodes)?;
    let count = nodes.len()?;
    if !(1..=MAX_STENCIL_NODES).contains(&count) {
        return Err(symrs_error(StencilError::NodeCount { count }));
    }
    let nodes = (0..count)
        .map(|index| exact::rational(&nodes.get_item(index)?))
        .collect::<PyResult<Vec<_>>>()?;
    let at = exact::rational(at)?;
    py.detach(|| {
        let weights = FiniteDifferenceWeights::new(&nodes, &at, derivative)?;
        let certificate = weights.certify();
        Ok::<_, StencilError>(PyFiniteDifferenceStencil {
            weights,
            certificate,
        })
    })
    .map_err(symrs_error)
}

fn emit_kernel(
    weights: &FiniteDifferenceWeights,
    target: KernelTarget,
) -> Result<String, StencilError> {
    let variables = (0..weights.terms().len())
        .map(|i| Symbol::new(format!("sample_{i}")))
        .collect::<Vec<_>>();
    let terms = weights
        .terms()
        .zip(&variables)
        .map(|((_, weight), sample)| {
            if !weight.is_zero()
                && !weight
                    .to_f64()
                    .is_some_and(|value| value.is_finite() && value != 0.0)
            {
                return Err(StencilError::UnrepresentableWeight {
                    weight: weight.to_string(),
                });
            }
            Ok(Expr::mul([
                Expr::from_normalized_rational(weight.clone()),
                Expr::symbol(sample.name()),
            ]))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let program = optimize_for_evaluation_with_variables(&Expr::add(terms), &variables)?;
    let name = "symrs_apply_stencil";
    Ok(match target {
        KernelTarget::C99 => emit_optimized_c(&program, name)?,
        KernelTarget::Rust => emit_optimized_rust(&program, name)?,
    })
}
