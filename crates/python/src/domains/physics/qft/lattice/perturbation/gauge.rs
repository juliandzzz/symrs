use num_rational::BigRational;
use pyo3::prelude::*;
use symrs::Expr;
use symrs_qft::lattice::perturbation::GaugeAction;

use super::{four_momentum, matrix4_rows};
use crate::coerce::{Rows, Scalar, expr_rational, fraction};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, rational_latex};
use crate::support::symrs_error;

/// Normalized isotropic SU(N) gauge loop action in four Euclidean dimensions.
#[pyclass(frozen, eq, name = "GaugeAction", module = "symrs.qft.lattice")]
#[derive(PartialEq)]
pub(in super::super) struct PyGaugeAction(pub(in super::super) GaugeAction);

#[pymethods]
impl PyGaugeAction {
    /// Return the Wilson action (1, 0, 0, 0).
    #[staticmethod]
    fn wilson() -> Self {
        Self(GaugeAction::wilson())
    }

    /// Return the tree-level on-shell Symanzik action (5/3, -1/12, 0, 0).
    #[staticmethod]
    fn tree_symanzik() -> Self {
        Self(GaugeAction::tree_symanzik())
    }

    /// Return the Iwasaki action with exact c1 = -0.331 and c0 = 3.648.
    #[staticmethod]
    fn iwasaki() -> Self {
        Self(GaugeAction::iwasaki())
    }

    /// Return the DBW2 action with exact c1 = -1.4088 and normalized c0 = 12.2704.
    #[staticmethod]
    fn dbw2() -> Self {
        Self(GaugeAction::dbw2())
    }

    /// Return an action from exact rational coefficients in loop order.
    /// Requires c0 + 8*c1 + 8*c2 + 16*c3 = 1; does not certify kernel stability.
    #[staticmethod]
    #[pyo3(signature = (c0, c1, c2=Scalar(Expr::integer(0)), c3=Scalar(Expr::integer(0))), text_signature = "(c0, c1, c2=0, c3=0)")]
    fn custom(c0: Scalar, c1: Scalar, c2: Scalar, c3: Scalar) -> PyResult<Self> {
        GaugeAction::custom(
            coefficient(c0)?,
            coefficient(c1)?,
            coefficient(c2)?,
            coefficient(c3)?,
        )
        .map(Self)
        .map_err(symrs_error)
    }

    /// Tuple of Fractions in plaquette, rectangle, parallelogram, chair order.
    #[getter]
    fn coefficients(&self, py: Python<'_>) -> PyResult<Coefficients> {
        let [c0, c1, c2, c3] = self.0.coefficients();
        Ok((
            fraction(py, c0)?,
            fraction(py, c1)?,
            fraction(py, c2)?,
            fraction(py, c3)?,
        ))
    }

    /// Return the color-stripped 4×4 quadratic kernel as rows of Expr.
    /// Use four real dimensionless momentum components and covariant gauge xi > 0.
    #[pyo3(signature = (momentum, gauge_parameter=Scalar(Expr::integer(1))), text_signature = "($self, momentum, gauge_parameter=1)")]
    fn kernel(
        &self,
        py: Python<'_>,
        momentum: Vec<Scalar>,
        gauge_parameter: Scalar,
    ) -> PyResult<Rows> {
        let momentum = four_momentum(momentum)?;
        py.detach(|| self.0.kernel(&momentum, &gauge_parameter.0))
            .map(matrix4_rows)
            .map_err(symrs_error)
    }

    /// Return the color-stripped free propagator as 4×4 rows of Expr.
    /// The covariant gauge parameter xi is nonnegative; xi=0 gives the Landau limit.
    #[pyo3(signature = (momentum, gauge_parameter=Scalar(Expr::integer(1))), text_signature = "($self, momentum, gauge_parameter=1)")]
    fn propagator(
        &self,
        py: Python<'_>,
        momentum: Vec<Scalar>,
        gauge_parameter: Scalar,
    ) -> PyResult<Rows> {
        let momentum = four_momentum(momentum)?;
        py.detach(|| self.0.propagator(&momentum, &gauge_parameter.0))
            .map(matrix4_rows)
            .map_err(symrs_error)
    }

    /// Return the exact one-axis transverse kernel Taylor polynomial through order.
    /// Expands (hat² - c1*hat⁴)/spacing² in scalar momentum; hat = 2*sin(spacing*p/2).
    /// Requires positive spacing and 0 <= order <= 64.
    #[pyo3(signature = (momentum, order=6, spacing=Scalar(Expr::integer(1))), text_signature = "($self, momentum, order=6, spacing=1)")]
    fn axis_kernel_taylor(
        &self,
        py: Python<'_>,
        momentum: Scalar,
        order: usize,
        spacing: Scalar,
    ) -> PyResult<PyExpr> {
        py.detach(|| self.0.axis_kernel_taylor(&momentum.0, order, &spacing.0))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn __repr__(&self) -> String {
        let [c0, c1, c2, c3] = self.0.coefficients();
        format!("GaugeAction(c0={c0}, c1={c1}, c2={c2}, c3={c3})")
    }

    fn _repr_latex_(&self) -> String {
        let coefficients = self
            .0
            .coefficients()
            .iter()
            .map(rational_latex)
            .collect::<Vec<_>>()
            .join(",");
        inline_math(&format!("(c_0,c_1,c_2,c_3) = ({coefficients})"))
    }
}

type Coefficients = (Py<PyAny>, Py<PyAny>, Py<PyAny>, Py<PyAny>);

fn coefficient(value: Scalar) -> PyResult<BigRational> {
    if !value.0.domain_conditions().is_empty() {
        return Err(symrs_error(
            "gauge loop coefficients must be unconditional exact rationals",
        ));
    }
    expr_rational(&value.0)
}
