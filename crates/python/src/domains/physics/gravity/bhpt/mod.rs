//! Schwarzschild and Kerr master equations, angular series, and Leaver resonances.

use std::collections::BTreeMap;

use num_complex::Complex64;
use num_rational::BigRational;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyComplex, PyFloat};
use symrs::Expr;
use symrs::math::{BinaryPrecision, HighPrecisionComplex, HighPrecisionReal, evaluate_complex};
use symrs_gravity::SecondOrderOde;
use symrs_gravity::bhpt::schwarzschild::{self, DarbouxPair};
use symrs_gravity::bhpt::spectrum::{self, LeaverRadial, RadialCoefficients};
use symrs_gravity::bhpt::teukolsky::KerrMode;

use super::PySecondOrderOde;
use crate::coerce::{Scalar, Variable, expr, fractions};
use crate::core::latex::{inline_math, latex};
use crate::core::{PyComplexFloat, PyExpr};
use crate::support::symrs_error;

mod response;

pub(super) fn nonnegative_ell(ell: i64) -> PyResult<u32> {
    u32::try_from(ell)
        .map_err(|_| PyValueError::new_err("harmonic degree ell must be a nonnegative integer"))
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PySecondOrderOde>()?;
    module.add_class::<PyDarbouxPair>()?;
    module.add_class::<PyTeukolskyMode>()?;
    module.add_class::<PyLeaverRadial>()?;
    module.add_class::<PyRadialCoefficients>()?;
    module.add_function(wrap_pyfunction!(regge_wheeler, module)?)?;
    module.add_function(wrap_pyfunction!(zerilli, module)?)?;
    module.add_function(wrap_pyfunction!(regge_wheeler_ode, module)?)?;
    module.add_function(wrap_pyfunction!(zerilli_ode, module)?)?;
    module.add_function(wrap_pyfunction!(spheroidal_eigenvalue_series, module)?)?;
    module.add_function(wrap_pyfunction!(radial_separation_series, module)?)?;
    module.add_function(wrap_pyfunction!(kerr_leaver_radial, module)?)?;
    module.add_function(wrap_pyfunction!(schwarzschild_leaver_radial, module)?)?;
    module.add_function(wrap_pyfunction!(schwarzschild_leaver_residual, module)?)?;
    module.add_function(wrap_pyfunction!(schwarzschild_leaver_root, module)?)?;
    module.add_function(wrap_pyfunction!(
        schwarzschild_gravitational_fundamental,
        module
    )?)?;
    response::register(module)
}

/// The Chandrasekhar intertwiner of the spin-2 axial and polar potentials.
#[pyclass(frozen, name = "DarbouxPair", module = "symrs.gravity.bhpt")]
struct PyDarbouxPair(DarbouxPair);

#[pymethods]
impl PyDarbouxPair {
    #[new]
    fn new(radius: Variable, mass: Scalar, ell: Scalar) -> PyResult<Self> {
        DarbouxPair::new(radius.0, &mass.0, &ell.0)
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn regge_wheeler(&self) -> PyExpr {
        PyExpr::from_expr(self.0.regge_wheeler.clone())
    }

    #[getter]
    fn zerilli(&self) -> PyExpr {
        PyExpr::from_expr(self.0.zerilli.clone())
    }

    #[getter]
    fn superpotential(&self) -> PyExpr {
        PyExpr::from_expr(self.0.superpotential.clone())
    }

    #[getter]
    fn beta(&self) -> PyExpr {
        PyExpr::from_expr(self.0.beta.clone())
    }

    /// Maps an axial solution and its tortoise derivative to the polar solution.
    fn axial_to_polar(&self, axial: Scalar, axial_star_prime: Scalar) -> PyExpr {
        PyExpr::from_expr(self.0.axial_to_polar(&axial.0, &axial_star_prime.0))
    }

    /// Inverse on a frequency eigenspace away from omega_squared=beta.
    fn polar_to_axial(
        &self,
        polar: Scalar,
        polar_star_prime: Scalar,
        omega_squared: Scalar,
    ) -> PyResult<PyExpr> {
        self.0
            .polar_to_axial(&polar.0, &polar_star_prime.0, &omega_squared.0)
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    /// Certifies both Darboux potential identities on their common domain.
    fn certify(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| self.0.certify()).map_err(symrs_error)
    }

    /// Ratio of polar to axial reflection amplitudes for incidence from infinity.
    fn reflection_phase(&self, omega: Scalar) -> PyResult<PyExpr> {
        self.0
            .reflection_phase(&omega.0)
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn __repr__(&self) -> String {
        format!(
            "DarbouxPair(superpotential={}, beta={})",
            self.0.superpotential, self.0.beta
        )
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r#"\begin{{aligned}}V_{{\mathrm{{RW}}}}&={}\\V_{{\mathrm{{Z}}}}&={}\\W&={}\\\beta&={}\end{{aligned}}"#,
            latex(&self.0.regge_wheeler),
            latex(&self.0.zerilli),
            latex(&self.0.superpotential),
            latex(&self.0.beta)
        ))
    }
}

/// Teukolsky mode with phase exp(-i*omega*t + i*m*phi) and dimensional Kerr spin a.
#[pyclass(frozen, name = "TeukolskyMode", module = "symrs.gravity.bhpt")]
struct PyTeukolskyMode(KerrMode);

#[pymethods]
impl PyTeukolskyMode {
    #[new]
    fn new(
        spin: i8,
        m: i32,
        mass: Scalar,
        a: Scalar,
        omega: Scalar,
        angular_eigenvalue: Scalar,
    ) -> PyResult<Self> {
        KerrMode::new(spin, m, mass.0, a.0, omega.0, angular_eigenvalue.0)
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn radial_separation_constant(&self) -> PyExpr {
        PyExpr::from_expr(self.0.radial_separation_constant())
    }

    /// Radial equation in Boyer-Lindquist r.
    fn radial(&self, r: Scalar) -> PyResult<PySecondOrderOde> {
        self.0
            .radial(&r.0)
            .map(PySecondOrderOde)
            .map_err(symrs_error)
    }

    /// Angular equation in u = cos(theta).
    fn angular(&self, u: Scalar) -> PyResult<PySecondOrderOde> {
        self.0
            .angular(&u.0)
            .map(PySecondOrderOde)
            .map_err(symrs_error)
    }

    fn __repr__(&self) -> String {
        format!(
            "TeukolskyMode(radial_separation_constant={})",
            self.0.radial_separation_constant()
        )
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r#"\lambda={}"#,
            latex(&self.0.radial_separation_constant())
        ))
    }
}

/// Exact radial Leaver recurrence in the horizon variable.
#[pyclass(frozen, name = "LeaverRadial", module = "symrs.gravity.bhpt")]
struct PyLeaverRadial(LeaverRadial);

#[pymethods]
impl PyLeaverRadial {
    fn coefficients(&self, n: u64) -> PyRadialCoefficients {
        PyRadialCoefficients(self.0.coefficients(n))
    }

    fn __repr__(&self) -> String {
        let RadialCoefficients { alpha, beta, .. } = self.0.coefficients(0);
        format!("LeaverRadial(alpha_0={alpha}, beta_0={beta})")
    }

    fn _repr_latex_(&self) -> String {
        let start = self.0.coefficients(0);
        inline_math(&format!(
            r#"\begin{{aligned}}\alpha_n u_{{n+1}}+\beta_n u_n+\gamma_n u_{{n-1}} &= 0,\quad u_{{-1}}=0\\ \alpha_0 &= {}\\ \beta_0 &= {}\end{{aligned}}"#,
            latex(&start.alpha),
            latex(&start.beta)
        ))
    }
}

/// A row of `alpha*u[n+1] + beta*u[n] + gamma*u[n-1] = 0`.
#[pyclass(frozen, eq, name = "RadialCoefficients", module = "symrs.gravity.bhpt")]
#[derive(PartialEq, Eq)]
struct PyRadialCoefficients(RadialCoefficients);

#[pymethods]
impl PyRadialCoefficients {
    #[getter]
    fn alpha(&self) -> PyExpr {
        PyExpr::from_expr(self.0.alpha.clone())
    }

    #[getter]
    fn beta(&self) -> PyExpr {
        PyExpr::from_expr(self.0.beta.clone())
    }

    #[getter]
    fn gamma(&self) -> PyExpr {
        PyExpr::from_expr(self.0.gamma.clone())
    }

    fn __repr__(&self) -> String {
        format!(
            "RadialCoefficients(alpha={}, beta={}, gamma={})",
            self.0.alpha, self.0.beta, self.0.gamma
        )
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r#"\begin{{aligned}}\alpha&={}\\\beta&={}\\\gamma&={}\end{{aligned}}"#,
            latex(&self.0.alpha),
            latex(&self.0.beta),
            latex(&self.0.gamma)
        ))
    }
}

/// Schwarzschild Regge-Wheeler potential for integer field spin 0, 1, or 2.
#[pyfunction]
#[pyo3(signature = (r, mass, ell, *, spin = 2))]
fn regge_wheeler(r: Scalar, mass: Scalar, ell: Scalar, spin: i64) -> PyResult<PyExpr> {
    regge_wheeler_potential(&r.0, &mass.0, &ell.0, spin).map(PyExpr::from_expr)
}

/// Schwarzschild even-parity gravitational potential.
#[pyfunction]
fn zerilli(r: Scalar, mass: Scalar, ell: Scalar) -> PyResult<PyExpr> {
    schwarzschild::zerilli(&r.0, &mass.0, &ell.0)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Regge-Wheeler master equation; derivatives are with respect to r_*.
#[pyfunction]
#[pyo3(signature = (r, mass, ell, omega, *, spin = 2))]
fn regge_wheeler_ode(
    r: Scalar,
    mass: Scalar,
    ell: Scalar,
    omega: Scalar,
    spin: i64,
) -> PyResult<PySecondOrderOde> {
    let potential = regge_wheeler_potential(&r.0, &mass.0, &ell.0, spin)?;
    Ok(tortoise_ode(&omega.0, potential))
}

/// Zerilli master equation; derivatives are with respect to r_*.
#[pyfunction]
fn zerilli_ode(r: Scalar, mass: Scalar, ell: Scalar, omega: Scalar) -> PyResult<PySecondOrderOde> {
    let potential = schwarzschild::zerilli(&r.0, &mass.0, &ell.0).map_err(symrs_error)?;
    Ok(tortoise_ode(&omega.0, potential))
}

/// Exact angular eigenvalue coefficients in c=a*omega, starting at c**0.
#[pyfunction]
fn spheroidal_eigenvalue_series(
    py: Python<'_>,
    spin: i32,
    ell: i64,
    m: i32,
    order: usize,
) -> PyResult<Vec<Py<PyAny>>> {
    let ell = nonnegative_ell(ell)?;
    let series = py
        .detach(|| spectrum::spheroidal_eigenvalue_series(spin, ell, m, order))
        .map_err(symrs_error)?;
    fractions(py, series.iter())
}

/// Exact coefficients of lambda=A+c**2-2*m*c, starting at c**0.
#[pyfunction]
fn radial_separation_series(
    py: Python<'_>,
    spin: i32,
    ell: i64,
    m: i32,
    order: usize,
) -> PyResult<Vec<Py<PyAny>>> {
    let ell = nonnegative_ell(ell)?;
    let series = py
        .detach(|| spectrum::radial_separation_series(spin, ell, m, order))
        .map_err(symrs_error)?;
    fractions(py, series.iter())
}

/// Exact Kerr recurrence for chi=a/M, w=M*omega and the angular eigenvalue A.
#[pyfunction]
fn kerr_leaver_radial(
    spin: i32,
    m: i32,
    chi: Scalar,
    w: Scalar,
    angular_a: Scalar,
) -> PyResult<PyLeaverRadial> {
    spectrum::kerr_leaver_radial(spin, m, &chi.0, &w.0, &angular_a.0)
        .map(PyLeaverRadial)
        .map_err(symrs_error)
}

/// Exact nonrotating recurrence with the angular eigenvalue fixed by (spin, ell).
#[pyfunction]
fn schwarzschild_leaver_radial(spin: i32, ell: i64, w: Scalar) -> PyResult<PyLeaverRadial> {
    let ell = nonnegative_ell(ell)?;
    spectrum::schwarzschild_leaver_radial(spin, ell, &w.0)
        .map(PyLeaverRadial)
        .map_err(symrs_error)
}

/// Truncated continued-fraction residual at w=M*omega and the given binary precision.
#[pyfunction]
#[pyo3(signature = (spin, ell, w, depth, *, precision_bits = 160))]
fn schwarzschild_leaver_residual(
    py: Python<'_>,
    spin: i32,
    ell: i64,
    w: &Bound<'_, PyAny>,
    depth: u32,
    precision_bits: u32,
) -> PyResult<PyComplexFloat> {
    let ell = nonnegative_ell(ell)?;
    let precision = BinaryPrecision::new(precision_bits).map_err(symrs_error)?;
    let frequency = high_precision_frequency(w, precision)?;
    let residual = py
        .detach(|| spectrum::schwarzschild_leaver_residual(spin, ell, &frequency, depth))
        .map_err(symrs_error)?;
    Ok(complex_float(&residual))
}

/// Finds M*omega near two seeds by a secant solve and a doubled-depth residual check.
#[pyfunction]
#[pyo3(signature = (spin, ell, first, second, *, depth = 1024, precision_bits = 160))]
fn schwarzschild_leaver_root(
    py: Python<'_>,
    spin: i32,
    ell: i64,
    first: &Bound<'_, PyAny>,
    second: &Bound<'_, PyAny>,
    depth: u32,
    precision_bits: u32,
) -> PyResult<PyComplexFloat> {
    let ell = nonnegative_ell(ell)?;
    let precision = BinaryPrecision::new(precision_bits).map_err(symrs_error)?;
    let first = high_precision_frequency(first, precision)?;
    let second = high_precision_frequency(second, precision)?;
    let root = py
        .detach(|| spectrum::schwarzschild_leaver_root(spin, ell, first, second, depth))
        .map_err(symrs_error)?;
    Ok(complex_float(&root))
}

/// Positive-real-part Schwarzschild gravitational fundamental M*omega (s=-2, ell=2).
#[pyfunction]
fn schwarzschild_gravitational_fundamental(py: Python<'_>) -> PyResult<PyComplexFloat> {
    let root = py
        .detach(spectrum::schwarzschild_gravitational_fundamental)
        .map_err(symrs_error)?;
    Ok(complex_float(&root))
}

fn regge_wheeler_potential(r: &Expr, mass: &Expr, ell: &Expr, spin: i64) -> PyResult<Expr> {
    let spin = u8::try_from(spin)
        .map_err(|_| symrs_error(format!("Regge–Wheeler spin must be 0, 1 or 2, got {spin}")))?;
    schwarzschild::regge_wheeler(r, mass, ell, spin).map_err(symrs_error)
}

fn tortoise_ode(omega: &Expr, potential: Expr) -> PySecondOrderOde {
    PySecondOrderOde(SecondOrderOde {
        second: Expr::integer(1),
        first: Expr::integer(0),
        value: omega * omega - potential,
    })
}

fn high_precision_frequency(
    w: &Bound<'_, PyAny>,
    precision: BinaryPrecision,
) -> PyResult<HighPrecisionComplex> {
    if let Ok(value) = w.cast::<PyComplexFloat>() {
        let (real, imaginary) = value.borrow().parts();
        return from_rational_parts(&real, &imaginary, precision);
    }
    if w.is_instance_of::<PyComplex>() || w.is_instance_of::<PyFloat>() {
        let value: Complex64 = w.extract()?;
        let real = HighPrecisionReal::from_f64(value.re, precision).map_err(symrs_error)?;
        let imaginary = HighPrecisionReal::from_f64(value.im, precision).map_err(symrs_error)?;
        return HighPrecisionComplex::new(real, imaginary).map_err(symrs_error);
    }
    let exact = expr(w)?;
    w.py()
        .detach(|| evaluate_complex(&exact, &BTreeMap::new(), precision))
        .map_err(symrs_error)
}

fn from_rational_parts(
    real: &BigRational,
    imaginary: &BigRational,
    precision: BinaryPrecision,
) -> PyResult<HighPrecisionComplex> {
    let real = HighPrecisionReal::from_rational(real, precision).map_err(symrs_error)?;
    let imaginary = HighPrecisionReal::from_rational(imaginary, precision).map_err(symrs_error)?;
    HighPrecisionComplex::new(real, imaginary).map_err(symrs_error)
}

fn complex_float(value: &HighPrecisionComplex) -> PyComplexFloat {
    PyComplexFloat::new(value.real().to_rational(), value.imaginary().to_rational())
}
