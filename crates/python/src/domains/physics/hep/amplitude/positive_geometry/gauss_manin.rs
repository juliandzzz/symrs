use pyo3::prelude::*;
use symrs_algebra::{Polynomial, RationalFunctionMatrix};

use super::{pg, rational_function};
use crate::coerce::{Rows, Scalar, Variable, expr_rational, fraction};
use crate::core::PyExpr;
use crate::core::latex::{bmatrix, inline_math, latex, rational_latex};
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<CoupledTwist2D>()?;
    module.add_class::<GaussManinFibration>()
}

/// A polynomial-factor twist with exact rational exponents and ordered fiber/base coordinates.
#[pyclass(frozen, module = "symrs.hep")]
struct CoupledTwist2D(pg::CoupledTwist2D);

#[pymethods]
impl CoupledTwist2D {
    #[new]
    fn new(
        py: Python<'_>,
        z1: Variable,
        z2: Variable,
        factors: Vec<(Scalar, Scalar)>,
    ) -> PyResult<Self> {
        let factors = factors
            .into_iter()
            .map(|(p, a)| Ok((p.0, expr_rational(&a.0)?)))
            .collect::<PyResult<Vec<_>>>()?;
        py.detach(|| {
            let factors = factors
                .into_iter()
                .map(|(p, a)| Polynomial::from_expr(&p).map(|p| (p, a)))
                .collect::<Result<_, _>>()
                .map_err(symrs_error)?;
            pg::CoupledTwist2D::new(z1.0, z2.0, factors)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    /// Returns the reciprocal twist.
    fn dual(&self) -> Self {
        Self(self.0.dual())
    }

    fn _repr_latex_(&self) -> String {
        let factors = self
            .0
            .factors()
            .iter()
            .map(|(p, a)| {
                format!(
                    r"\left({}\right)^{{{}}}",
                    latex(&p.to_expr()),
                    rational_latex(a)
                )
            })
            .collect::<Vec<_>>();
        let product = if factors.is_empty() {
            "1".to_owned()
        } else {
            factors.join(" ")
        };
        inline_math(&format!("u = {product}"))
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Coupled twist",
            "Polynomial factors with exact rational exponents",
            &[("Factors", self.0.factors().len().to_string())],
        )
    }
}

/// Exact two-dimensional twisted intersection via Gauss–Manin recursion.
#[pyclass(frozen, module = "symrs.hep")]
struct GaussManinFibration(pg::GaussManinFibration);

#[pymethods]
impl GaussManinFibration {
    #[new]
    fn new(py: Python<'_>, twist: &CoupledTwist2D) -> PyResult<Self> {
        py.detach(|| pg::GaussManinFibration::new(&twist.0))
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn fiber_rank(&self) -> usize {
        self.0.fiber_rank()
    }

    fn fiber_intersection_matrix(&self) -> PyResult<Rows> {
        fibration_rows(self.0.fiber_intersection_matrix())
    }

    #[pyo3(signature = (dual=false))]
    fn gauss_manin_connection(&self, dual: bool) -> PyResult<Rows> {
        fibration_rows(if dual {
            self.0.dual_gauss_manin_connection()
        } else {
            self.0.gauss_manin_connection()
        })
    }

    fn intersection_number(
        &self,
        py: Python<'_>,
        left: Scalar,
        right: Scalar,
    ) -> PyResult<Py<PyAny>> {
        let (left, right) = (rational_function(&left)?, rational_function(&right)?);
        let result = py
            .detach(|| self.0.intersection_number(&left, &right))
            .map_err(symrs_error)?;
        fraction(py, &result)
    }

    fn verify_connection_compatibility(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| self.0.verify_connection_compatibility())
            .map_err(symrs_error)
    }

    fn _repr_latex_(&self) -> PyResult<String> {
        let matrix = self.fiber_intersection_matrix()?;
        Ok(inline_math(&format!(
            "C = {}",
            bmatrix(
                matrix
                    .iter()
                    .map(|row| row.iter().map(|value| latex(&value.inner)))
            )
        )))
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Gauss–Manin fibration",
            "Exact twisted cohomology pairing",
            &[("Fiber rank", self.fiber_rank().to_string())],
        )
    }
}

fn fibration_rows(matrix: &RationalFunctionMatrix) -> PyResult<Rows> {
    matrix
        .iter_rows()
        .map(|row| {
            row.iter()
                .map(|value| value.to_expr().map(PyExpr::from_expr).map_err(symrs_error))
                .collect()
        })
        .collect()
}
