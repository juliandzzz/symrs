//! Cold Stix/Appleton–Hartree, ideal-MHD Friedrichs, and kinetic plasma dispersion.

use pyo3::prelude::*;
use symrs_continuum::plasma::{cold, kinetic, mhd};

use crate::coerce::Scalar;
use crate::core::PyExpr;
use crate::core::latex::{bmatrix, inline_math, latex};
use crate::support::symrs_error;

/// Registers the plasma dispersion classes and free functions.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyColdMode>()?;
    module.add_class::<PyColdSpecies>()?;
    module.add_class::<PyColdModeDispersion>()?;
    module.add_class::<PyAppletonHartree>()?;
    module.add_class::<PyColdRoots>()?;
    module.add_class::<PyStixDielectric>()?;
    module.add_class::<PyMhdBranches>()?;
    module.add_class::<PyFriedrichsDispersion>()?;
    module.add_class::<PyLangmuirApproximation>()?;
    module.add_function(wrap_pyfunction!(landau_z, module)?)?;
    module.add_function(wrap_pyfunction!(landau_z_at_zero, module)?)?;
    module.add_function(wrap_pyfunction!(landau_z_ode_rhs, module)?)?;
    module.add_function(wrap_pyfunction!(landau_z_taylor_coefficients, module)?)?;
    module.add_function(wrap_pyfunction!(landau_z_poincare_coefficients, module)?)?;
    module.add_function(wrap_pyfunction!(
        maxwellian_longitudinal_dielectric,
        module
    )?)?;
    module.add(
        "__doc__",
        "Cold Stix/Appleton–Hartree roots, ideal-MHD Friedrichs branches, and kinetic Landau/Langmuir dispersion.",
    )
}

/// A decoupled cold-plasma polarization at parallel or perpendicular incidence.
#[pyclass(
    eq,
    eq_int,
    from_py_object,
    frozen,
    name = "ColdMode",
    module = "symrs.continuum.plasma"
)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PyColdMode {
    Ordinary,
    Extraordinary,
    RightHand,
    LeftHand,
}

impl From<PyColdMode> for cold::ColdMode {
    fn from(mode: PyColdMode) -> Self {
        match mode {
            PyColdMode::Ordinary => Self::Ordinary,
            PyColdMode::Extraordinary => Self::Extraordinary,
            PyColdMode::RightHand => Self::RightHand,
            PyColdMode::LeftHand => Self::LeftHand,
        }
    }
}

/// One cold-plasma species with a squared plasma frequency and signed cyclotron frequency.
#[pyclass(frozen, eq, name = "ColdSpecies", module = "symrs.continuum.plasma")]
#[derive(Clone, PartialEq)]
struct PyColdSpecies(cold::ColdSpecies);

#[pymethods]
impl PyColdSpecies {
    #[new]
    fn new(plasma_frequency_squared: Scalar, cyclotron_frequency: Scalar) -> Self {
        Self(cold::ColdSpecies::new(
            plasma_frequency_squared.0,
            cyclotron_frequency.0,
        ))
    }

    /// Candidate `R` and `L` pole frequencies `(-Ω, Ω)`, or `None` for an inactive species.
    fn cyclotron_poles(&self) -> Option<(PyExpr, PyExpr)> {
        let [minus, plus] = self.0.cyclotron_poles()?;
        Some((PyExpr::from_expr(minus), PyExpr::from_expr(plus)))
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\begin{{aligned}}\omega_p^2 &= {}\\ \Omega &= {}\end{{aligned}}",
            latex(self.0.plasma_frequency_squared()),
            latex(self.0.cyclotron_frequency())
        ))
    }

    fn __repr__(&self) -> String {
        format!("ColdSpecies({:?})", self.0)
    }
}

/// A decoupled refractive-index relation `denominator * n² = numerator`.
#[pyclass(
    frozen,
    eq,
    name = "ColdModeDispersion",
    module = "symrs.continuum.plasma"
)]
#[derive(Clone, PartialEq)]
struct PyColdModeDispersion(cold::ColdModeDispersion);

#[pymethods]
impl PyColdModeDispersion {
    /// The finite `n²` of the selected polarization.
    fn n_squared(&self) -> PyResult<PyExpr> {
        self.0
            .n_squared()
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    /// The `(numerator, denominator)` factors whose zeros classify cutoffs and poles.
    fn boundary_factors(&self) -> (PyExpr, PyExpr) {
        let (numerator, denominator) = self.0.boundary_factors();
        (
            PyExpr::from_expr(numerator.clone()),
            PyExpr::from_expr(denominator.clone()),
        )
    }

    fn _repr_latex_(&self) -> String {
        let (numerator, denominator) = self.0.boundary_factors();
        inline_math(&format!(
            r"\left({}\right)n^2 = {}",
            latex(denominator),
            latex(numerator)
        ))
    }

    fn __repr__(&self) -> String {
        let (numerator, denominator) = self.0.boundary_factors();
        format!("ColdModeDispersion(numerator={numerator}, denominator={denominator})")
    }
}

/// The Appleton–Hartree determinant `A (n²)² - B n² + C` on the dielectric domain.
#[pyclass(
    frozen,
    eq,
    name = "AppletonHartree",
    module = "symrs.continuum.plasma"
)]
#[derive(Clone, PartialEq)]
struct PyAppletonHartree(cold::AppletonHartree);

#[pymethods]
impl PyAppletonHartree {
    /// The coefficients `(A, B, C)`.
    fn coefficients(&self) -> (PyExpr, PyExpr, PyExpr) {
        let [a, b, c] = self.0.coefficients();
        (
            PyExpr::from_expr(a.clone()),
            PyExpr::from_expr(b.clone()),
            PyExpr::from_expr(c.clone()),
        )
    }

    /// The determinant evaluated at a candidate `n²`, with frequency denominators retained.
    fn determinant(&self, n_squared: Scalar) -> PyExpr {
        PyExpr::from_expr(self.0.determinant(&n_squared.0))
    }

    /// The finite algebraic roots in the quadratic, linear, or constant degree-drop case.
    fn finite_roots(&self) -> PyResult<PyColdRoots> {
        self.0.finite_roots().map(PyColdRoots).map_err(symrs_error)
    }

    fn _repr_latex_(&self) -> String {
        let [a, b, c] = self.0.coefficients();
        inline_math(&format!(
            r"\left({}\right)n^4-\left({}\right)n^2+\left({}\right)=0",
            latex(a),
            latex(b),
            latex(c)
        ))
    }

    fn __repr__(&self) -> String {
        let [a, b, c] = self.0.coefficients();
        format!("AppletonHartree(A={a}, B={b}, C={c})")
    }
}

/// The finite-root case selected by the Appleton–Hartree leading coefficient.
#[pyclass(frozen, eq, name = "ColdRoots", module = "symrs.continuum.plasma")]
#[derive(Clone, PartialEq)]
struct PyColdRoots(cold::ColdRoots);

#[pymethods]
impl PyColdRoots {
    /// One of `"quadratic"`, `"linear"`, or `"constant"`.
    #[getter]
    fn kind(&self) -> &'static str {
        match &self.0 {
            cold::ColdRoots::Quadratic { .. } => "quadratic",
            cold::ColdRoots::Linear(_) => "linear",
            cold::ColdRoots::Constant(_) => "constant",
        }
    }

    /// The positive-square-root quadratic root, if the quadratic case applies.
    #[getter]
    fn plus(&self) -> Option<PyExpr> {
        match &self.0 {
            cold::ColdRoots::Quadratic { plus, .. } => Some(PyExpr::from_expr(plus.clone())),
            _ => None,
        }
    }

    /// The negative-square-root quadratic root, if the quadratic case applies.
    #[getter]
    fn minus(&self) -> Option<PyExpr> {
        match &self.0 {
            cold::ColdRoots::Quadratic { minus, .. } => Some(PyExpr::from_expr(minus.clone())),
            _ => None,
        }
    }

    /// The finite `C/B` root, if the linear case applies.
    #[getter]
    fn linear(&self) -> Option<PyExpr> {
        match &self.0 {
            cold::ColdRoots::Linear(value) => Some(PyExpr::from_expr(value.clone())),
            _ => None,
        }
    }

    /// The constant determinant, if the `A = B = 0` case applies.
    #[getter]
    fn constant(&self) -> Option<PyExpr> {
        match &self.0 {
            cold::ColdRoots::Constant(value) => Some(PyExpr::from_expr(value.clone())),
            _ => None,
        }
    }

    fn _repr_latex_(&self) -> String {
        let body = match &self.0 {
            cold::ColdRoots::Quadratic { plus, minus } => {
                format!(r"n_+^2 = {},\qquad n_-^2={}", latex(plus), latex(minus))
            }
            cold::ColdRoots::Linear(value) => format!(r"n^2 = {}", latex(value)),
            cold::ColdRoots::Constant(value) => {
                format!(r"C={},\qquad\text{{constant determinant}}", latex(value))
            }
        };
        inline_math(&body)
    }

    fn __repr__(&self) -> String {
        match &self.0 {
            cold::ColdRoots::Quadratic { plus, minus } => {
                format!("ColdRoots(kind='quadratic', plus={plus}, minus={minus})")
            }
            cold::ColdRoots::Linear(value) => format!("ColdRoots(kind='linear', linear={value})"),
            cold::ColdRoots::Constant(value) => {
                format!("ColdRoots(kind='constant', constant={value})")
            }
        }
    }
}

/// Relative dielectric tensor and dispersion outputs for a cold magnetized plasma.
#[pyclass(frozen, eq, name = "StixDielectric", module = "symrs.continuum.plasma")]
#[derive(Clone, PartialEq)]
struct PyStixDielectric(cold::StixDielectric);

#[pymethods]
impl PyStixDielectric {
    #[new]
    fn new(omega: Scalar, species: Vec<PyRef<'_, PyColdSpecies>>) -> PyResult<Self> {
        let species = species
            .iter()
            .map(|species| species.0.clone())
            .collect::<Vec<_>>();
        cold::StixDielectric::new(&omega.0, &species)
            .map(Self)
            .map_err(symrs_error)
    }

    /// The Stix entries `(S, D, P)` with `D` changing sign under `Ω → -Ω`.
    fn stix_parameters(&self) -> (PyExpr, PyExpr, PyExpr) {
        let [s, d, p] = self.0.stix_parameters();
        (
            PyExpr::from_expr(s),
            PyExpr::from_expr(d),
            PyExpr::from_expr(p),
        )
    }

    /// The Cartesian dielectric matrix with `B_0` along `+z`.
    fn tensor(&self) -> Vec<Vec<PyExpr>> {
        self.0
            .tensor()
            .into_iter()
            .map(|row| row.into_iter().map(PyExpr::from_expr).collect())
            .collect()
    }

    /// The Appleton–Hartree determinant at a real angle with the given cosine.
    fn appleton_hartree(&self, cos_theta: Scalar) -> PyAppletonHartree {
        PyAppletonHartree(self.0.appleton_hartree(&cos_theta.0))
    }

    /// The decoupled relation for the selected polarization.
    fn mode(&self, mode: PyColdMode) -> PyColdModeDispersion {
        PyColdModeDispersion(self.0.mode(mode.into()))
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\varepsilon_r = {}",
            bmatrix(self.0.tensor().iter().map(|row| row.iter().map(latex)))
        ))
    }

    fn __repr__(&self) -> String {
        let [s, d, p] = self.0.stix_parameters();
        format!("StixDielectric(S={s}, D={d}, P={p})")
    }
}

/// The shear Alfvén, fast, and slow squared frequencies of ideal MHD.
#[pyclass(frozen, eq, name = "MhdBranches", module = "symrs.continuum.plasma")]
#[derive(Clone, PartialEq)]
struct PyMhdBranches(mhd::MhdBranches);

#[pymethods]
impl PyMhdBranches {
    #[getter]
    fn alfven_squared(&self) -> PyExpr {
        PyExpr::from_expr(self.0.alfven_squared.clone())
    }

    #[getter]
    fn fast_squared(&self) -> PyExpr {
        PyExpr::from_expr(self.0.fast_squared.clone())
    }

    #[getter]
    fn slow_squared(&self) -> PyExpr {
        PyExpr::from_expr(self.0.slow_squared.clone())
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\begin{{aligned}}\omega_\mathrm{{A}}^2 &= {}\\ \omega_\mathrm{{fast}}^2 &= {}\\ \omega_\mathrm{{slow}}^2 &= {}\end{{aligned}}",
            latex(&self.0.alfven_squared),
            latex(&self.0.fast_squared),
            latex(&self.0.slow_squared)
        ))
    }

    fn __repr__(&self) -> String {
        format!(
            "MhdBranches(alfven_squared={}, fast_squared={}, slow_squared={})",
            self.0.alfven_squared, self.0.fast_squared, self.0.slow_squared
        )
    }
}

/// Friedrichs wave-normal dispersion of homogeneous ideal MHD.
#[pyclass(
    frozen,
    eq,
    name = "FriedrichsDispersion",
    module = "symrs.continuum.plasma"
)]
#[derive(Clone, PartialEq)]
struct PyFriedrichsDispersion(mhd::FriedrichsDispersion);

#[pymethods]
impl PyFriedrichsDispersion {
    #[new]
    fn new(
        k_parallel: Scalar,
        k_perpendicular: Scalar,
        sound_speed_squared: Scalar,
        alfven_speed_squared: Scalar,
    ) -> Self {
        Self(mhd::FriedrichsDispersion::new(
            &k_parallel.0,
            &k_perpendicular.0,
            &sound_speed_squared.0,
            &alfven_speed_squared.0,
        ))
    }

    /// The monic Friedrichs polynomial in `u = ω²`.
    fn polynomial(&self, omega_squared: Scalar) -> PyExpr {
        PyExpr::from_expr(self.0.polynomial(&omega_squared.0))
    }

    /// The exact shear Alfvén, fast, and slow squared frequencies.
    fn branches(&self) -> PyResult<PyMhdBranches> {
        self.0.branches().map(PyMhdBranches).map_err(symrs_error)
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"P(u) = {},\qquad u=\omega^2",
            latex(&self.0.polynomial(&symrs::Expr::symbol("u")))
        ))
    }

    fn __repr__(&self) -> String {
        format!("FriedrichsDispersion({:?})", self.0)
    }
}

/// Leading real frequency and weak Landau damping of the Langmuir branch.
#[pyclass(
    frozen,
    eq,
    name = "LangmuirApproximation",
    module = "symrs.continuum.plasma"
)]
#[derive(Clone, PartialEq)]
struct PyLangmuirApproximation(kinetic::LangmuirApproximation);

#[pymethods]
impl PyLangmuirApproximation {
    /// The small-`k λ_D` expansion for Maxwellian electrons with immobile ions.
    #[staticmethod]
    fn weakly_damped(plasma_frequency: Scalar, k_lambda_d: Scalar) -> PyResult<Self> {
        kinetic::LangmuirApproximation::weakly_damped(&plasma_frequency.0, &k_lambda_d.0)
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn real_frequency_squared(&self) -> PyExpr {
        PyExpr::from_expr(self.0.real_frequency_squared.clone())
    }

    #[getter]
    fn damping_rate(&self) -> PyExpr {
        PyExpr::from_expr(self.0.damping_rate.clone())
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\begin{{aligned}}\omega_r^2 &= {}\\ \gamma &= {}\end{{aligned}}",
            latex(&self.0.real_frequency_squared),
            latex(&self.0.damping_rate)
        ))
    }

    fn __repr__(&self) -> String {
        format!(
            "LangmuirApproximation(real_frequency_squared={}, damping_rate={})",
            self.0.real_frequency_squared, self.0.damping_rate
        )
    }
}

/// The exact Landau-contour plasma dispersion function `Z(z)`.
#[pyfunction]
fn landau_z(z: Scalar) -> PyExpr {
    PyExpr::from_expr(kinetic::landau_z(&z.0))
}

/// The boundary value `Z(0) = i√π`.
#[pyfunction]
fn landau_z_at_zero() -> PyExpr {
    PyExpr::from_expr(kinetic::landau_z_at_zero())
}

/// The first-order ODE right-hand side `Z'(z) = -2 (1 + z Z(z))`.
#[pyfunction]
fn landau_z_ode_rhs(z: Scalar, value: Scalar) -> PyExpr {
    PyExpr::from_expr(kinetic::landau_z_ode_rhs(&z.0, &value.0))
}

/// The first `terms` Taylor coefficients in ascending powers of `z`.
#[pyfunction]
fn landau_z_taylor_coefficients(terms: usize) -> Vec<PyExpr> {
    kinetic::landau_z_taylor_coefficients(terms)
        .into_iter()
        .map(PyExpr::from_expr)
        .collect()
}

/// The first `terms` Poincaré coefficients of the powers `z^(-2n-1)`.
#[pyfunction]
fn landau_z_poincare_coefficients(terms: usize) -> Vec<PyExpr> {
    kinetic::landau_z_poincare_coefficients(terms)
        .into_iter()
        .map(PyExpr::from_expr)
        .collect()
}

/// The Maxwellian electron longitudinal dielectric `1 + (1 + z Z(z))/(k λ_D)²`.
#[pyfunction]
fn maxwellian_longitudinal_dielectric(z: Scalar, k_lambda_d: Scalar) -> PyResult<PyExpr> {
    kinetic::maxwellian_longitudinal_dielectric(&z.0, &k_lambda_d.0)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}
