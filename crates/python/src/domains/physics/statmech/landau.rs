//! Exact scalar Landau free energies, coexistence curves, and thermal powers.

use num_rational::BigRational;
use pyo3::prelude::*;
use symrs_statmech::rg::landau;

use crate::coerce::{fraction, rational};
use crate::core::latex::{inline_math, rational_latex};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<LandauPotential>()?;
    module.add_class::<ZeroFieldTransition>()?;
    module.add_class::<CoexistenceHeat>()?;
    module.add_class::<MeanFieldPoint>()?;
    module.add_class::<ThermalExponents>()
}

/// Scalar free energy r*x^2/2 + u*x^4/4 + w*x^6/6 - h*x.
#[pyclass(frozen, module = "symrs.statmech.rg")]
struct LandauPotential(landau::LandauPotential);

#[pymethods]
impl LandauPotential {
    #[new]
    fn new(
        r: &Bound<'_, PyAny>,
        u: &Bound<'_, PyAny>,
        w: &Bound<'_, PyAny>,
        h: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        landau::LandauPotential::new(rational(r)?, rational(u)?, rational(w)?, rational(h)?)
            .map(Self)
            .map_err(symrs_error)
    }

    /// Quadratic and external-field controls (r, h).
    #[getter]
    fn controls(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let (r, h) = self.0.controls();
        Ok((fraction(py, r)?, fraction(py, h)?))
    }
    fn free_energy(&self, py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.free_energy(&rational(x)?))
    }
    fn equation_of_state(&self, py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.equation_of_state(&rational(x)?))
    }
    fn curvature(&self, py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.curvature(&rational(x)?))
    }

    #[staticmethod]
    fn zero_field_coexistence(
        u: &Bound<'_, PyAny>,
        w: &Bound<'_, PyAny>,
    ) -> PyResult<ZeroFieldTransition> {
        landau::LandauPotential::zero_field_coexistence(rational(u)?, rational(w)?)
            .map(ZeroFieldTransition)
            .map_err(symrs_error)
    }
    #[staticmethod]
    fn wing_coexistence(
        w: &Bound<'_, PyAny>,
        a: &Bound<'_, PyAny>,
        b: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        landau::LandauPotential::wing_coexistence(rational(w)?, &rational(a)?, &rational(b)?)
            .map(Self)
            .map_err(symrs_error)
    }
    #[staticmethod]
    fn spinodal(
        u: &Bound<'_, PyAny>,
        w: &Bound<'_, PyAny>,
        x: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        landau::LandauPotential::spinodal(rational(u)?, rational(w)?, &rational(x)?)
            .map(Self)
            .map_err(symrs_error)
    }

    /// Test coexistence at a and b and return signed heat data using (dr/dT, du/dT, dw/dT).
    fn coexistence_heat(
        &self,
        a: &Bound<'_, PyAny>,
        b: &Bound<'_, PyAny>,
        temperature: &Bound<'_, PyAny>,
        slopes: Slopes<'_>,
    ) -> PyResult<CoexistenceHeat> {
        let [dr, du, dw] = temperature_slopes(slopes)?;
        self.0
            .coexistence_heat(
                &rational(a)?,
                &rational(b)?,
                &rational(temperature)?,
                [&dr, &du, &dw],
            )
            .map(CoexistenceHeat)
            .map_err(symrs_error)
    }
    fn _repr_latex_(&self) -> String {
        let (r, h) = self.0.controls();
        inline_math(&format!(
            r"r={},\qquad h={}",
            rational_latex(r),
            rational_latex(h)
        ))
    }

    fn __repr__(&self) -> String {
        let (r, h) = self.0.controls();
        format!("LandauPotential(r={r}, h={h}, ...)")
    }
}

#[pyclass(frozen, module = "symrs.statmech.rg")]
struct ZeroFieldTransition(landau::ZeroFieldTransition);

#[pymethods]
impl ZeroFieldTransition {
    #[getter]
    fn potential(&self) -> LandauPotential {
        LandauPotential(self.0.potential().clone())
    }
    #[getter]
    fn squared_jump(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.squared_jump())
    }
    fn melting_heat(
        &self,
        py: Python<'_>,
        temperature: &Bound<'_, PyAny>,
        slopes: Slopes<'_>,
    ) -> PyResult<Py<PyAny>> {
        let [dr, du, dw] = temperature_slopes(slopes)?;
        fraction(
            py,
            &self
                .0
                .melting_heat(&rational(temperature)?, [&dr, &du, &dw])
                .map_err(symrs_error)?,
        )
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\Delta(x^2) = {},\qquad h=0",
            rational_latex(self.0.squared_jump())
        ))
    }

    fn __repr__(&self) -> String {
        format!(
            "ZeroFieldTransition(squared_jump={})",
            self.0.squared_jump()
        )
    }
}

#[pyclass(frozen, module = "symrs.statmech.rg")]
struct CoexistenceHeat(landau::CoexistenceHeat);

#[pymethods]
impl CoexistenceHeat {
    #[getter]
    fn entropy_jump(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.entropy_jump)
    }
    #[getter]
    fn latent_heat(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.latent_heat)
    }
    #[getter]
    fn field_slope(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.field_slope)
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\begin{{aligned}}\Delta S &={}\\ L &={}\\ \mathrm{{d}}h/\mathrm{{d}}T &={}\end{{aligned}}",
            rational_latex(&self.0.entropy_jump),
            rational_latex(&self.0.latent_heat),
            rational_latex(&self.0.field_slope)
        ))
    }

    fn __repr__(&self) -> String {
        format!("CoexistenceHeat(latent_heat={})", self.0.latent_heat)
    }
}

#[pyclass(eq, eq_int, from_py_object, frozen, module = "symrs.statmech.rg")]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum MeanFieldPoint {
    Critical,
    Tricritical,
}

#[pymethods]
impl MeanFieldPoint {
    fn exponents(&self) -> ThermalExponents {
        let point = match self {
            Self::Critical => landau::MeanFieldPoint::Critical,
            Self::Tricritical => landau::MeanFieldPoint::Tricritical,
        };
        ThermalExponents(point.exponents())
    }

    fn _repr_latex_(&self) -> String {
        self.exponents()._repr_latex_()
    }
}

#[pyclass(frozen, module = "symrs.statmech.rg")]
struct ThermalExponents(landau::ThermalExponents);

#[pymethods]
impl ThermalExponents {
    #[getter]
    fn alpha(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.alpha)
    }
    #[getter]
    fn beta(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.beta)
    }
    #[getter]
    fn gamma(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.gamma)
    }
    #[getter]
    fn delta(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.delta)
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\begin{{aligned}}\alpha &={}\\ \beta &={}\\ \gamma &={}\\ \delta &={}\end{{aligned}}",
            rational_latex(&self.0.alpha),
            rational_latex(&self.0.beta),
            rational_latex(&self.0.gamma),
            rational_latex(&self.0.delta)
        ))
    }

    fn __repr__(&self) -> String {
        format!(
            "ThermalExponents(alpha={}, beta={}, gamma={}, delta={})",
            self.0.alpha, self.0.beta, self.0.gamma, self.0.delta
        )
    }
}

type Slopes<'py> = (Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>);
fn temperature_slopes((dr, du, dw): Slopes<'_>) -> PyResult<[BigRational; 3]> {
    Ok([rational(&dr)?, rational(&du)?, rational(&dw)?])
}
