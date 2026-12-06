//! Vector spherical harmonics, bulk Fresnel dispersion, and Zernike modes.

use num_bigint::BigInt;
use pyo3::prelude::*;
use symrs::Expr;
use symrs_amo_optics::optics::{media, spherical, zernike};

use crate::coerce::{Rows, Scalar, fraction, rational, wrap_exprs};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    super::mie::register(module)?;
    super::paraxial::register(module)?;
    super::polarization::register(module)?;
    module.add_class::<VectorFamily>()?;
    module.add_class::<SphericalHarmonic>()?;
    module.add_class::<UniaxialSheets>()?;
    module.add_class::<Helicity>()?;
    module.add_class::<BiIsotropic>()?;
    module.add_class::<ZernikeMode>()?;
    module.add_class::<ZernikeRadial>()?;
    module.add_function(wrap_pyfunction!(fresnel_matrix, module)?)?;
    module.add_function(wrap_pyfunction!(fresnel_determinant, module)?)?;
    module.add_function(wrap_pyfunction!(uniaxial_sheets, module)?)?;
    module.add_function(wrap_pyfunction!(uniaxial_indices, module)?)?;
    module.add(
        "__doc__",
        "Multipoles, Mie scattering, anisotropic dispersion, polarization and paraxial optics.",
    )
}

/// The radial, surface-gradient, and toroidal vector harmonics.
#[pyclass(eq, eq_int, from_py_object, frozen, module = "symrs.amo_optics.optics")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum VectorFamily {
    Radial,
    Poloidal,
    Toroidal,
}

/// Scalar and vector spherical harmonics with Condon–Shortley phase.
#[pyclass(frozen, module = "symrs.amo_optics.optics")]
struct SphericalHarmonic(spherical::SphericalHarmonic);

#[pymethods]
impl SphericalHarmonic {
    #[new]
    fn new(degree: u32, order: i32) -> PyResult<Self> {
        spherical::SphericalHarmonic::new(degree, order)
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn quantum_numbers(&self) -> (u32, i32) {
        self.0.quantum_numbers()
    }

    #[getter]
    fn angular_eigenvalue(&self) -> u32 {
        self.0.angular_eigenvalue()
    }

    fn scalar(&self, theta: Scalar, phi: Scalar) -> PyResult<PyExpr> {
        self.0
            .scalar(&theta.0, &phi.0)
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    /// Components in the orthonormal (radial, colatitude, azimuth) frame.
    fn vector(
        &self,
        family: VectorFamily,
        theta: Scalar,
        phi: Scalar,
    ) -> PyResult<(PyExpr, PyExpr, PyExpr)> {
        self.0
            .vector(family.into(), &theta.0, &phi.0)
            .map(expr_triple)
            .map_err(symrs_error)
    }

    fn inner_product(&self, left: VectorFamily, other: &Self, right: VectorFamily) -> u32 {
        self.0.inner_product(left.into(), other.0, right.into())
    }

    /// Coefficient of the scalar harmonic in the divergence of f times the vector harmonic.
    fn divergence(
        &self,
        family: VectorFamily,
        radius: Scalar,
        f: Scalar,
        f_prime: Scalar,
    ) -> PyResult<PyExpr> {
        self.0
            .divergence(family.into(), &radius.0, &f.0, &f_prime.0)
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    /// Radial, poloidal and toroidal coefficients of the curl of f times the harmonic.
    fn curl(
        &self,
        family: VectorFamily,
        radius: Scalar,
        f: Scalar,
        f_prime: Scalar,
    ) -> PyResult<(PyExpr, PyExpr, PyExpr)> {
        self.0
            .curl(family.into(), &radius.0, &f.0, &f_prime.0)
            .map(expr_triple)
            .map_err(symrs_error)
    }

    fn _repr_latex_(&self) -> String {
        let (degree, order) = self.0.quantum_numbers();
        inline_math(&format!(
            r"Y_{{{degree}}}^{{{order}}}(\theta,\phi),\qquad \ell(\ell+1) = {}",
            self.0.angular_eigenvalue()
        ))
    }

    fn __repr__(&self) -> String {
        let (degree, order) = self.0.quantum_numbers();
        format!("SphericalHarmonic(degree={degree}, order={order})")
    }
}

/// Maxwell electric-field matrix ε + [n×] μ⁻¹ [n×], with n = ck/ω.
#[pyfunction]
fn fresnel_matrix(epsilon: [[Scalar; 3]; 3], inverse_mu: [[Scalar; 3]; 3], n: [Scalar; 3]) -> Rows {
    let [epsilon, inverse_mu] = [epsilon, inverse_mu].map(tensor3);
    media::fresnel_matrix(&epsilon, &inverse_mu, &n.map(|value| value.0))
        .into_iter()
        .map(wrap_exprs)
        .collect()
}

/// Exact bulk Fresnel dispersion equation; its zero set gives the wave normals.
#[pyfunction]
fn fresnel_determinant(
    epsilon: [[Scalar; 3]; 3],
    inverse_mu: [[Scalar; 3]; 3],
    n: [Scalar; 3],
) -> PyResult<PyExpr> {
    let [epsilon, inverse_mu] = [epsilon, inverse_mu].map(tensor3);
    media::fresnel_determinant(&epsilon, &inverse_mu, &n.map(|value| value.0))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Ordinary and extraordinary sheets of a uniaxial medium with optic axis z.
#[pyclass(frozen, module = "symrs.amo_optics.optics")]
struct UniaxialSheets(media::UniaxialSheets);

#[pymethods]
impl UniaxialSheets {
    #[getter]
    fn ordinary(&self) -> PyExpr {
        PyExpr::from_expr(self.0.ordinary().clone())
    }

    #[getter]
    fn extraordinary(&self) -> PyExpr {
        PyExpr::from_expr(self.0.extraordinary().clone())
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\begin{{aligned}}\text{{Ordinary: }}&{}=0\\ \text{{Extraordinary: }}&{}=0\end{{aligned}}",
            latex(self.0.ordinary()),
            latex(self.0.extraordinary())
        ))
    }

    fn __repr__(&self) -> String {
        format!(
            "UniaxialSheets(ordinary={}, extraordinary={})",
            self.0.ordinary(),
            self.0.extraordinary()
        )
    }
}

#[pyfunction]
fn uniaxial_sheets(
    epsilon_perp: Scalar,
    epsilon_parallel: Scalar,
    mu: Scalar,
    n: [Scalar; 3],
) -> PyResult<UniaxialSheets> {
    media::uniaxial_sheets(
        &epsilon_perp.0,
        &epsilon_parallel.0,
        &mu.0,
        &n.map(|value| value.0),
    )
    .map(UniaxialSheets)
    .map_err(symrs_error)
}

/// Nonnegative ordinary and extraordinary indices at angle θ to the optic axis.
#[pyfunction]
fn uniaxial_indices(
    epsilon_perp: Scalar,
    epsilon_parallel: Scalar,
    mu: Scalar,
    theta: Scalar,
) -> PyResult<(PyExpr, PyExpr)> {
    let [ordinary, extraordinary] =
        media::uniaxial_indices(&epsilon_perp.0, &epsilon_parallel.0, &mu.0, &theta.0)
            .map_err(symrs_error)?;
    Ok((
        PyExpr::from_expr(ordinary),
        PyExpr::from_expr(extraordinary),
    ))
}

/// Circular polarization in a right-handed transverse frame.
#[pyclass(eq, eq_int, from_py_object, frozen, module = "symrs.amo_optics.optics")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum Helicity {
    Positive,
    Negative,
}

/// Bi-isotropic medium with Tellegen and chirality parameters.
#[pyclass(frozen, module = "symrs.amo_optics.optics")]
struct BiIsotropic(media::BiIsotropic);

#[pymethods]
impl BiIsotropic {
    #[new]
    fn new(epsilon: Scalar, mu: Scalar, tellegen: Scalar, chirality: Scalar) -> Self {
        Self(media::BiIsotropic::new(
            epsilon.0,
            mu.0,
            tellegen.0,
            chirality.0,
        ))
    }

    fn dispersion(&self, n: Scalar, helicity: Helicity) -> PyResult<PyExpr> {
        self.0
            .dispersion(&n.0, helicity.into())
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn refractive_index(&self, helicity: Helicity) -> PyResult<PyExpr> {
        self.0
            .refractive_index(helicity.into())
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn _repr_latex_(&self) -> String {
        let [epsilon, mu, tellegen, chirality] = self.0.parameters();
        inline_math(&format!(
            r"\begin{{aligned}}\epsilon &= {}\\ \mu &= {}\\ \tau &= {}\\ \kappa &= {}\end{{aligned}}",
            latex(epsilon),
            latex(mu),
            latex(tellegen),
            latex(chirality)
        ))
    }

    fn __repr__(&self) -> &'static str {
        "BiIsotropic()"
    }
}

/// Real Zernike mode on the unit disk, with signed azimuthal order.
#[pyclass(frozen, module = "symrs.amo_optics.optics")]
struct ZernikeMode(zernike::ZernikeMode);

#[pymethods]
impl ZernikeMode {
    #[new]
    fn new(n: u32, m: i32) -> PyResult<Self> {
        zernike::ZernikeMode::new(n, m)
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn radial(&self) -> ZernikeRadial {
        ZernikeRadial(self.0.radial().clone())
    }

    #[getter]
    fn azimuthal_order(&self) -> i32 {
        self.0.azimuthal_order()
    }

    fn angular_factor(&self, angle: Scalar) -> PyExpr {
        PyExpr::from_expr(self.0.angular_factor(&angle.0))
    }

    fn to_expr(&self, radius: Scalar, angle: Scalar) -> PyExpr {
        PyExpr::from_expr(self.0.to_expr(&radius.0, &angle.0))
    }

    fn disk_inner_product(&self, other: &Self) -> PyExpr {
        PyExpr::from_expr(self.0.disk_inner_product(&other.0))
    }

    fn _repr_latex_(&self) -> String {
        let n = self.0.radial().degree();
        let m = self.0.azimuthal_order();
        let expression = self
            .0
            .to_expr(&symrs::Expr::symbol("rho"), &symrs::Expr::symbol("theta"));
        inline_math(&format!(
            r"Z_{{{n}}}^{{{m}}}(\rho,\theta) = {}",
            latex(&expression)
        ))
    }

    fn __repr__(&self) -> String {
        format!(
            "ZernikeMode(n={}, m={})",
            self.0.radial().degree(),
            self.0.azimuthal_order()
        )
    }
}

/// Radial polynomial R_n^|m| with R_n^|m|(1) = 1.
#[pyclass(frozen, module = "symrs.amo_optics.optics")]
struct ZernikeRadial(zernike::ZernikeRadial);

#[pymethods]
impl ZernikeRadial {
    #[new]
    fn new(n: u32, m: i32) -> PyResult<Self> {
        zernike::ZernikeRadial::new(n, m)
            .map(Self)
            .map_err(symrs_error)
    }

    #[getter]
    fn degree(&self) -> u32 {
        self.0.degree()
    }

    #[getter]
    fn order(&self) -> u32 {
        self.0.order()
    }

    #[getter]
    fn coefficients(&self) -> Vec<(u32, BigInt)> {
        self.0
            .coefficients()
            .map(|(power, coefficient)| (power, coefficient.clone()))
            .collect()
    }

    fn evaluate(&self, py: Python<'_>, radius: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.evaluate(&rational(radius)?))
    }

    fn to_expr(&self, radius: Scalar) -> PyExpr {
        PyExpr::from_expr(self.0.to_expr(&radius.0))
    }

    fn inner_product(&self, py: Python<'_>, other: &Self) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.inner_product(&other.0))
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"R_{{{}}}^{{{}}}(\rho) = {}",
            self.0.degree(),
            self.0.order(),
            latex(&self.0.to_expr(&symrs::Expr::symbol("rho")))
        ))
    }

    fn __repr__(&self) -> String {
        format!("ZernikeRadial(n={}, m={})", self.0.degree(), self.0.order())
    }
}

impl From<VectorFamily> for spherical::VectorFamily {
    fn from(value: VectorFamily) -> Self {
        match value {
            VectorFamily::Radial => Self::Radial,
            VectorFamily::Poloidal => Self::Poloidal,
            VectorFamily::Toroidal => Self::Toroidal,
        }
    }
}

impl From<Helicity> for media::Helicity {
    fn from(value: Helicity) -> Self {
        match value {
            Helicity::Positive => Self::Positive,
            Helicity::Negative => Self::Negative,
        }
    }
}

fn tensor3(values: [[Scalar; 3]; 3]) -> media::Tensor3 {
    values.map(|row| row.map(|value| value.0))
}

fn expr_triple([x, y, z]: [Expr; 3]) -> (PyExpr, PyExpr, PyExpr) {
    (
        PyExpr::from_expr(x),
        PyExpr::from_expr(y),
        PyExpr::from_expr(z),
    )
}
