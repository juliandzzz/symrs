//! Static tidal response and low-frequency Mano–Suzuki–Takasugi expansions.

use pyo3::prelude::*;
use symrs_gravity::bhpt::response::{
    self, KerrMode, MstExpansion, Spin, StaticRadial, TangherliniResponse,
};

use crate::coerce::{fraction, rational, wrap_exprs};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex, rational_latex};
use crate::display::html::{card, details, table};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PySpin>()?;
    module.add_class::<PyKerrMode>()?;
    module.add_class::<PyStaticRadial>()?;
    module.add_class::<PyMstExpansion>()?;
    module.add_class::<PyTangherliniResponse>()?;
    module.add_function(wrap_pyfunction!(static_response, module)?)?;
    module.add_function(wrap_pyfunction!(mst_low_frequency, module)?)?;
    module.add_function(wrap_pyfunction!(tangherlini_scalar_response, module)?)?;
    module.add_function(wrap_pyfunction!(tangherlini_tensor_response, module)?)
}

/// Bosonic field spin; its response equation uses the negative Teukolsky weight.
#[pyclass(
    eq,
    eq_int,
    from_py_object,
    frozen,
    name = "Spin",
    module = "symrs.gravity.bhpt"
)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PySpin {
    Scalar = 0,
    Electromagnetic = 1,
    Gravitational = 2,
}

/// A subextremal Kerr harmonic. Static response accepts a symbolic spin variable;
/// MST requires an exact rational.
#[pyclass(frozen, eq, name = "KerrMode", module = "symrs.gravity.bhpt")]
#[derive(PartialEq, Eq)]
struct PyKerrMode(KerrMode);

#[pymethods]
impl PyKerrMode {
    #[new]
    fn new(spin: PySpin, ell: i64, m: i32, chi: &Bound<'_, PyAny>) -> PyResult<Self> {
        let ell = super::nonnegative_ell(ell)?;
        if let Ok(value) = chi.cast::<PyExpr>() {
            let value = value.borrow();
            if let Some(symbol) = value.inner.as_symbol()
                && value.inner.domain_conditions().is_empty()
            {
                return KerrMode::from_spin_symbol(spin.into(), ell, m, symbol.clone())
                    .map(Self)
                    .map_err(symrs_error);
            }
        }
        KerrMode::new(spin.into(), ell, m, rational(chi)?)
            .map(Self)
            .map_err(symrs_error)
    }

    /// A nonrotating mode, whose response is independent of m.
    #[staticmethod]
    fn schwarzschild(spin: PySpin, ell: i64) -> PyResult<Self> {
        let ell = super::nonnegative_ell(ell)?;
        KerrMode::schwarzschild(spin.into(), ell)
            .map(Self)
            .map_err(symrs_error)
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.0)
    }

    fn _repr_latex_(&self) -> String {
        let (spin, ell, m) = self.0.harmonic();
        let weight = -(spin as i32);
        inline_math(&format!(
            r#"s={weight},\quad \ell={ell},\quad m={m},\quad \chi={}"#,
            latex(self.0.chi())
        ))
    }
}

/// Static ingoing Kerr solution and its exact connection coefficient.
#[pyclass(frozen, name = "StaticRadial", module = "symrs.gravity.bhpt")]
struct PyStaticRadial(StaticRadial);

#[pymethods]
impl PyStaticRadial {
    /// Ascending coefficients of the horizon polynomial, normalized to P(0)=1.
    fn polynomial_coefficients(&self, py: Python<'_>) -> Vec<PyExpr> {
        py.detach(|| wrap_exprs(self.0.polynomial_coefficients()))
    }

    /// Real phase parameter a*m/(r_plus-r_minus).
    #[getter]
    fn horizon_drag(&self) -> PyExpr {
        PyExpr::from_expr(self.0.horizon_drag())
    }

    /// Analytically separated falling branch relative to the growing one.
    #[getter]
    fn connection_coefficient(&self) -> PyExpr {
        PyExpr::from_expr(self.0.connection_coefficient())
    }

    /// The real part of the static connection coefficient.
    #[getter]
    fn conservative_love(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.conservative_love())
    }

    fn certifies_horizon_polynomial(&self, py: Python<'_>) -> bool {
        py.detach(|| self.0.certifies_horizon_polynomial())
    }

    fn __repr__(&self) -> String {
        format!(
            "StaticRadial(connection_coefficient={})",
            self.0.connection_coefficient()
        )
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r#"\begin{{aligned}}a m/(r_+-r_-)&={}\\C_{{\mathrm{{connection}}}}&={}\\\operatorname{{Re}} C_{{\mathrm{{connection}}}}&={}\end{{aligned}}"#,
            latex(&self.0.horizon_drag()),
            latex(&self.0.connection_coefficient()),
            rational_latex(self.0.conservative_love())
        ))
    }
}

/// Exact ingoing MST expansion through epsilon**2, with epsilon=2*M*omega.
#[pyclass(frozen, name = "MstExpansion", module = "symrs.gravity.bhpt")]
struct PyMstExpansion(MstExpansion);

#[pymethods]
impl PyMstExpansion {
    #[getter]
    fn nu2(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.nu2())
    }

    /// Weights indexed by n=-3..=2 for ell=0, -4..=2 for ell=1, and -2..=2 otherwise, each in ascending powers of epsilon.
    fn weights(&self) -> Vec<(i32, (PyExpr, PyExpr, PyExpr))> {
        self.0
            .weights()
            .map(|(n, coefficients)| (n, expression_triplet(coefficients)))
            .collect()
    }

    /// Ascending horizon powers of the analytic factor p(x), not its prefactor.
    fn horizon_series(&self, py: Python<'_>, radial_order: u32) -> Vec<(PyExpr, PyExpr, PyExpr)> {
        py.detach(|| {
            self.0
                .horizon_series(radial_order)
                .into_iter()
                .map(expression_triplet)
                .collect()
        })
    }

    fn __repr__(&self) -> String {
        format!("MstExpansion(nu2={})", self.0.nu2())
    }

    fn _repr_html_(&self) -> String {
        let rows: Vec<_> = self
            .0
            .weights()
            .map(|(n, [c0, c1, c2])| {
                vec![
                    n.to_string(),
                    inline_math(&latex(&c0)),
                    inline_math(&latex(&c1)),
                    inline_math(&latex(&c2)),
                ]
            })
            .collect();
        let summary = card(
            "Mano–Suzuki–Takasugi expansion",
            "Ingoing mode through quadratic order in ε = 2Mω",
            &[(
                "Quadratic coefficient of ν",
                inline_math(&rational_latex(self.0.nu2())),
            )],
        );
        summary
            + &details(
                "Mode weights",
                &table(
                    &["Mode n", "Constant", "Linear in ε", "Quadratic in ε"],
                    &rows,
                ),
            )
    }
}

/// Static Tangherlini response: vanishing, finite, or logarithmic.
#[pyclass(
    frozen,
    eq,
    name = "TangherliniResponse",
    module = "symrs.gravity.bhpt"
)]
#[derive(PartialEq, Eq)]
struct PyTangherliniResponse(TangherliniResponse);

#[pymethods]
impl PyTangherliniResponse {
    #[getter]
    fn kind(&self) -> &'static str {
        match &self.0 {
            TangherliniResponse::Vanishing => "vanishing",
            TangherliniResponse::Finite(_) => "finite",
            TangherliniResponse::Logarithmic(_) => "logarithmic",
        }
    }

    /// Finite coefficient, present only for a nonresonant response.
    #[getter]
    fn finite_coefficient(&self) -> Option<PyExpr> {
        match &self.0 {
            TangherliniResponse::Finite(value) => Some(PyExpr::from_expr(value.clone())),
            _ => None,
        }
    }

    /// Coefficient of the logarithm, present only for a logarithmic response.
    #[getter]
    fn logarithmic_coefficient(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        match &self.0 {
            TangherliniResponse::Logarithmic(value) => fraction(py, value).map(Some),
            _ => Ok(None),
        }
    }

    fn __repr__(&self) -> String {
        format!("TangherliniResponse(kind={:?})", self.kind())
    }

    fn _repr_html_(&self) -> String {
        let coefficient = match &self.0 {
            TangherliniResponse::Vanishing => "0".to_owned(),
            TangherliniResponse::Finite(value) => inline_math(&latex(value)),
            TangherliniResponse::Logarithmic(value) => inline_math(&rational_latex(value)),
        };
        card(
            "Tangherlini tidal response",
            "Static response coefficient",
            &[
                ("Branch", self.kind().to_owned()),
                ("Coefficient", coefficient),
            ],
        )
    }
}

/// Exact static solution regular on the future Kerr horizon.
#[pyfunction]
fn static_response(py: Python<'_>, mode: &PyKerrMode) -> PyStaticRadial {
    py.detach(|| PyStaticRadial(response::static_response(&mode.0)))
}

/// Low-frequency MST solution through quadratic order.
#[pyfunction]
fn mst_low_frequency(py: Python<'_>, mode: &PyKerrMode) -> PyResult<PyMstExpansion> {
    py.detach(|| response::mst_low_frequency(&mode.0))
        .map(PyMstExpansion)
        .map_err(symrs_error)
}

/// Static massless-scalar response for spacetime dimension D >= 4.
#[pyfunction]
fn tangherlini_scalar_response(
    py: Python<'_>,
    dimension: u32,
    ell: i64,
) -> PyResult<PyTangherliniResponse> {
    let ell = super::nonnegative_ell(ell)?;
    py.detach(|| response::tangherlini_scalar_response(dimension, ell))
        .map(PyTangherliniResponse)
        .map_err(symrs_error)
}

/// Static Kodama-Ishibashi tensor response for D >= 5 and ell >= 2.
#[pyfunction]
fn tangherlini_tensor_response(
    py: Python<'_>,
    dimension: u32,
    ell: i64,
) -> PyResult<PyTangherliniResponse> {
    let ell = super::nonnegative_ell(ell)?;
    py.detach(|| response::tangherlini_tensor_response(dimension, ell))
        .map(PyTangherliniResponse)
        .map_err(symrs_error)
}

impl From<PySpin> for Spin {
    fn from(value: PySpin) -> Self {
        match value {
            PySpin::Scalar => Self::Scalar,
            PySpin::Electromagnetic => Self::Electromagnetic,
            PySpin::Gravitational => Self::Gravitational,
        }
    }
}

fn expression_triplet([a, b, c]: [crate::core::Expr; 3]) -> (PyExpr, PyExpr, PyExpr) {
    (
        PyExpr::from_expr(a),
        PyExpr::from_expr(b),
        PyExpr::from_expr(c),
    )
}
