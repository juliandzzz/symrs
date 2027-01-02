//! Exact partial waves, Rayleigh limits, and the lossless optical theorem.

use pyo3::prelude::*;
use symrs::{Expr, pi};
use symrs_amo_optics::optics::mie;

use crate::coerce::Scalar;
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex};
use crate::display::html::card;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<RiccatiBessel>()?;
    module.add_class::<MieMultipole>()?;
    module.add_class::<RayleighDipoles>()?;
    module.add_class::<MieEfficiencies>()?;
    module.add_class::<LosslessOpticalTheorem>()?;
    module.add_function(wrap_pyfunction!(riccati_bessel, module)?)?;
    module.add_function(wrap_pyfunction!(mie_multipole, module)?)?;
    module.add_function(wrap_pyfunction!(rayleigh_dipoles, module)?)?;
    module.add_function(wrap_pyfunction!(rayleigh_scattering_efficiency, module)?)?;
    module.add_function(wrap_pyfunction!(mie_efficiencies, module)?)?;
    module.add_function(wrap_pyfunction!(lossless_optical_theorem, module)?)?;
    Ok(())
}

/// Riccati–Bessel functions and their derivatives with respect to the argument.
#[pyclass(frozen, module = "symrs.amo_optics.optics")]
struct RiccatiBessel(mie::RiccatiBessel);

#[pymethods]
impl RiccatiBessel {
    #[getter]
    fn regular(&self) -> (PyExpr, PyExpr) {
        let (value, derivative) = self.0.regular();
        (
            PyExpr::from_expr(value.clone()),
            PyExpr::from_expr(derivative.clone()),
        )
    }

    #[getter]
    fn irregular(&self) -> (PyExpr, PyExpr) {
        let (value, derivative) = self.0.irregular();
        (
            PyExpr::from_expr(value.clone()),
            PyExpr::from_expr(derivative.clone()),
        )
    }

    #[getter]
    fn outgoing(&self) -> (PyExpr, PyExpr) {
        let (value, derivative) = self.0.outgoing();
        (PyExpr::from_expr(value), PyExpr::from_expr(derivative))
    }

    fn _repr_latex_(&self) -> String {
        let (regular, regular_prime) = self.0.regular();
        let (irregular, irregular_prime) = self.0.irregular();
        inline_math(&format!(
            r"\begin{{aligned}}\psi_n &= {}\\ \psi_n^{{\prime}} &= {}\\ \eta_n &= {}\\ \eta_n^{{\prime}} &= {}\end{{aligned}}",
            latex(regular),
            latex(regular_prime),
            latex(irregular),
            latex(irregular_prime)
        ))
    }

    fn __repr__(&self) -> &'static str {
        "RiccatiBessel()"
    }
}

/// Electric and magnetic coefficients of a single Mie partial wave.
#[pyclass(frozen, module = "symrs.amo_optics.optics")]
struct MieMultipole(mie::MieMultipole);

#[pymethods]
impl MieMultipole {
    #[getter]
    fn electric(&self) -> PyResult<PyExpr> {
        self.0
            .electric()
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    #[getter]
    fn magnetic(&self) -> PyResult<PyExpr> {
        self.0
            .magnetic()
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn _repr_latex_(&self) -> PyResult<String> {
        let a = self.0.electric().map_err(symrs_error)?;
        let b = self.0.magnetic().map_err(symrs_error)?;
        Ok(inline_math(&format!(
            r"a_n={},\qquad b_n={}",
            latex(&a),
            latex(&b)
        )))
    }

    fn __repr__(&self) -> &'static str {
        "MieMultipole()"
    }
}

/// Small-size leading electric and magnetic dipole amplitudes.
#[pyclass(frozen, module = "symrs.amo_optics.optics")]
struct RayleighDipoles(mie::RayleighDipoles);

#[pymethods]
impl RayleighDipoles {
    #[getter]
    fn electric(&self) -> PyExpr {
        PyExpr::from_expr(self.0.electric().clone())
    }

    #[getter]
    fn magnetic(&self) -> PyExpr {
        PyExpr::from_expr(self.0.magnetic().clone())
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\begin{{aligned}}a_1 &= {}\\ b_1 &= {}\end{{aligned}}",
            latex(self.0.electric()),
            latex(self.0.magnetic())
        ))
    }

    fn __repr__(&self) -> &'static str {
        "RayleighDipoles()"
    }
}

/// Finite Mie efficiencies, normalized by geometric cross section πr².
#[pyclass(frozen, module = "symrs.amo_optics.optics")]
struct MieEfficiencies(mie::MieEfficiencies);

#[pymethods]
impl MieEfficiencies {
    #[getter]
    fn forward_amplitude(&self) -> (PyExpr, PyExpr) {
        complex_parts(self.0.forward_amplitude())
    }

    #[getter]
    fn extinction(&self) -> PyExpr {
        PyExpr::from_expr(self.0.extinction().clone())
    }

    #[getter]
    fn scattering(&self) -> PyExpr {
        PyExpr::from_expr(self.0.scattering().clone())
    }

    #[getter]
    fn absorption(&self) -> PyExpr {
        PyExpr::from_expr(self.0.absorption().clone())
    }

    /// Extinction, scattering and absorption areas for this sphere radius.
    fn cross_sections(&self, radius: Scalar) -> (PyExpr, PyExpr, PyExpr) {
        let area = pi() * &radius.0 * &radius.0;
        (
            PyExpr::from_expr(&area * self.0.extinction()),
            PyExpr::from_expr(&area * self.0.scattering()),
            PyExpr::from_expr(&area * self.0.absorption()),
        )
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\begin{{aligned}}Q_{{\mathrm{{ext}}}} &= {}\\ Q_{{\mathrm{{sca}}}} &= {}\\ Q_{{\mathrm{{abs}}}} &= {}\end{{aligned}}",
            latex(self.0.extinction()),
            latex(self.0.scattering()),
            latex(self.0.absorption())
        ))
    }

    fn __repr__(&self) -> &'static str {
        "MieEfficiencies()"
    }
}

/// Finite lossless optical theorem: extinction equals scattering.
#[pyclass(frozen, module = "symrs.amo_optics.optics")]
struct LosslessOpticalTheorem(mie::LosslessOpticalTheorem);

#[pymethods]
impl LosslessOpticalTheorem {
    #[getter]
    fn forward_amplitude(&self) -> (PyExpr, PyExpr) {
        complex_parts(self.0.forward_amplitude())
    }

    #[getter]
    fn efficiency(&self) -> PyExpr {
        PyExpr::from_expr(self.0.efficiency().clone())
    }

    fn _repr_html_(&self) -> String {
        let [real, imaginary] = self.0.forward_amplitude();
        card(
            "Lossless optical theorem",
            "Extinction and scattering share the same efficiency",
            &[
                ("Common efficiency", self.0.efficiency().to_string()),
                ("Forward amplitude (real)", real.to_string()),
                ("Forward amplitude (imaginary)", imaginary.to_string()),
            ],
        )
    }

    fn __repr__(&self) -> &'static str {
        "LosslessOpticalTheorem()"
    }
}

#[pyfunction]
fn riccati_bessel(order: u32, z: Scalar) -> PyResult<RiccatiBessel> {
    mie::riccati_bessel(order, &z.0)
        .map(RiccatiBessel)
        .map_err(symrs_error)
}

#[pyfunction]
fn mie_multipole(
    py: Python<'_>,
    order: u32,
    size: Scalar,
    index: Scalar,
    permeability: Scalar,
) -> PyResult<MieMultipole> {
    py.detach(|| mie::mie_multipole(order, &size.0, &index.0, &permeability.0))
        .map(MieMultipole)
        .map_err(symrs_error)
}

#[pyfunction]
fn rayleigh_dipoles(
    size: Scalar,
    index: Scalar,
    permeability: Scalar,
) -> PyResult<RayleighDipoles> {
    mie::rayleigh_dipoles(&size.0, &index.0, &permeability.0)
        .map(RayleighDipoles)
        .map_err(symrs_error)
}

#[pyfunction]
fn rayleigh_scattering_efficiency(
    size: Scalar,
    index: Scalar,
    permeability: Scalar,
) -> PyResult<PyExpr> {
    mie::rayleigh_scattering_efficiency(&size.0, &index.0, &permeability.0)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

#[pyfunction]
fn mie_efficiencies(
    py: Python<'_>,
    max_order: u32,
    size: Scalar,
    index: Scalar,
    permeability: Scalar,
) -> PyResult<MieEfficiencies> {
    py.detach(|| mie::mie_efficiencies(max_order, &size.0, &index.0, &permeability.0))
        .map(MieEfficiencies)
        .map_err(symrs_error)
}

#[pyfunction]
fn lossless_optical_theorem(
    py: Python<'_>,
    max_order: u32,
    size: Scalar,
    index: Scalar,
    permeability: Scalar,
) -> PyResult<LosslessOpticalTheorem> {
    py.detach(|| mie::lossless_optical_theorem(max_order, &size.0, &index.0, &permeability.0))
        .map(LosslessOpticalTheorem)
        .map_err(symrs_error)
}

fn complex_parts([real, imaginary]: &[Expr; 2]) -> (PyExpr, PyExpr) {
    (
        PyExpr::from_expr(real.clone()),
        PyExpr::from_expr(imaginary.clone()),
    )
}
