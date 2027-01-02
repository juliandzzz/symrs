//! FLRW backgrounds, gauge-invariant scalar metric perturbations, and slow roll.

use pyo3::prelude::*;
use symrs_gravity::cosmology::perturbations::{
    FlrwBackground, ScalarMetric, SlowRollSpectrum,
    flat_fluid_potential as rust_flat_fluid_potential, mukhanov_sasaki as rust_mukhanov_sasaki,
    slow_roll_spectrum as rust_slow_roll_spectrum,
};

use super::PySecondOrderOde;
use crate::coerce::Scalar;
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyFlrwBackground>()?;
    module.add_class::<PyScalarMetric>()?;
    module.add_class::<PySlowRollSpectrum>()?;
    module.add_function(wrap_pyfunction!(flat_fluid_potential, module)?)?;
    module.add_function(wrap_pyfunction!(mukhanov_sasaki, module)?)?;
    module.add_function(wrap_pyfunction!(slow_roll_spectrum, module)?)?;
    Ok(())
}

/// A homogeneous FLRW background in conformal time.
#[pyclass(frozen, name = "FlrwBackground", module = "symrs.gravity.cosmology")]
struct PyFlrwBackground(FlrwBackground);

#[pymethods]
impl PyFlrwBackground {
    #[new]
    fn new(
        scale_factor: Scalar,
        conformal_hubble: Scalar,
        curvature: Scalar,
        cosmological_constant: Scalar,
        newton: Scalar,
    ) -> Self {
        Self(FlrwBackground {
            scale_factor: scale_factor.0,
            conformal_hubble: conformal_hubble.0,
            curvature: curvature.0,
            cosmological_constant: cosmological_constant.0,
            newton: newton.0,
        })
    }

    #[getter]
    fn scale_factor(&self) -> PyExpr {
        PyExpr::from_expr(self.0.scale_factor.clone())
    }

    #[getter]
    fn conformal_hubble(&self) -> PyExpr {
        PyExpr::from_expr(self.0.conformal_hubble.clone())
    }

    #[getter]
    fn curvature(&self) -> PyExpr {
        PyExpr::from_expr(self.0.curvature.clone())
    }

    #[getter]
    fn cosmological_constant(&self) -> PyExpr {
        PyExpr::from_expr(self.0.cosmological_constant.clone())
    }

    #[getter]
    fn newton(&self) -> PyExpr {
        PyExpr::from_expr(self.0.newton.clone())
    }

    /// Hamiltonian and acceleration residuals; both vanish on a solution.
    fn friedmann(
        &self,
        py: Python<'_>,
        density: Scalar,
        pressure: Scalar,
        hubble_prime: Scalar,
    ) -> PyResult<(PyExpr, PyExpr)> {
        py.detach(|| self.0.friedmann(&density.0, &pressure.0, &hubble_prime.0))
            .map(|[hamiltonian, acceleration]| {
                (
                    PyExpr::from_expr(hamiltonian),
                    PyExpr::from_expr(acceleration),
                )
            })
            .map_err(symrs_error)
    }

    fn __repr__(&self) -> String {
        format!(
            "FlrwBackground(scale_factor={}, conformal_hubble={}, curvature={}, cosmological_constant={}, newton={})",
            self.0.scale_factor,
            self.0.conformal_hubble,
            self.0.curvature,
            self.0.cosmological_constant,
            self.0.newton
        )
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r#"\begin{{aligned}}a&={}\\\mathcal{{H}}&={}\\K&={}\\\Lambda&={}\\G&={}\end{{aligned}}"#,
            latex(&self.0.scale_factor),
            latex(&self.0.conformal_hubble),
            latex(&self.0.curvature),
            latex(&self.0.cosmological_constant),
            latex(&self.0.newton)
        ))
    }
}

/// Scalar metric perturbations and the derivatives entering the Bardeen invariants.
#[pyclass(frozen, name = "ScalarMetric", module = "symrs.gravity.cosmology")]
struct PyScalarMetric(ScalarMetric);

#[pymethods]
impl PyScalarMetric {
    #[new]
    fn new(
        lapse: Scalar,
        curvature: Scalar,
        shift: Scalar,
        shift_prime: Scalar,
        spatial_shear_prime: Scalar,
        spatial_shear_second: Scalar,
    ) -> Self {
        Self(ScalarMetric {
            lapse: lapse.0,
            curvature: curvature.0,
            shift: shift.0,
            shift_prime: shift_prime.0,
            spatial_shear_prime: spatial_shear_prime.0,
            spatial_shear_second: spatial_shear_second.0,
        })
    }

    #[getter]
    fn lapse(&self) -> PyExpr {
        PyExpr::from_expr(self.0.lapse.clone())
    }

    #[getter]
    fn curvature(&self) -> PyExpr {
        PyExpr::from_expr(self.0.curvature.clone())
    }

    #[getter]
    fn shift(&self) -> PyExpr {
        PyExpr::from_expr(self.0.shift.clone())
    }

    #[getter]
    fn shift_prime(&self) -> PyExpr {
        PyExpr::from_expr(self.0.shift_prime.clone())
    }

    #[getter]
    fn spatial_shear_prime(&self) -> PyExpr {
        PyExpr::from_expr(self.0.spatial_shear_prime.clone())
    }

    #[getter]
    fn spatial_shear_second(&self) -> PyExpr {
        PyExpr::from_expr(self.0.spatial_shear_second.clone())
    }

    /// Returns `(Phi, Psi)`, the Bardeen lapse and curvature in longitudinal gauge.
    fn bardeen(&self, py: Python<'_>, conformal_hubble: Scalar) -> (PyExpr, PyExpr) {
        let [lapse, curvature] = py.detach(|| self.0.bardeen(&conformal_hubble.0));
        (PyExpr::from_expr(lapse), PyExpr::from_expr(curvature))
    }

    /// Curvature on the uniform-field (single-clock comoving) slice.
    fn comoving_curvature(
        &self,
        py: Python<'_>,
        conformal_hubble: Scalar,
        field_perturbation: Scalar,
        field_prime: Scalar,
    ) -> PyResult<PyExpr> {
        py.detach(|| {
            self.0
                .comoving_curvature(&conformal_hubble.0, &field_perturbation.0, &field_prime.0)
        })
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
    }

    fn __repr__(&self) -> String {
        format!(
            "ScalarMetric(lapse={}, curvature={}, shift={}, shift_prime={}, spatial_shear_prime={}, spatial_shear_second={})",
            self.0.lapse,
            self.0.curvature,
            self.0.shift,
            self.0.shift_prime,
            self.0.spatial_shear_prime,
            self.0.spatial_shear_second
        )
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r#"\begin{{aligned}}A&={}\\\psi&={}\\B&={}\\B'&={}\\E'&={}\\E''&={}\end{{aligned}}"#,
            latex(&self.0.lapse),
            latex(&self.0.curvature),
            latex(&self.0.shift),
            latex(&self.0.shift_prime),
            latex(&self.0.spatial_shear_prime),
            latex(&self.0.spatial_shear_second)
        ))
    }
}

/// First-order Hubble-flow predictions for a canonical single-field inflaton.
#[pyclass(frozen, name = "SlowRollSpectrum", module = "symrs.gravity.cosmology")]
struct PySlowRollSpectrum(SlowRollSpectrum);

#[pymethods]
impl PySlowRollSpectrum {
    #[getter]
    fn scalar_tilt_minus_one(&self) -> PyExpr {
        PyExpr::from_expr(self.0.scalar_tilt_minus_one.clone())
    }

    #[getter]
    fn tensor_tilt(&self) -> PyExpr {
        PyExpr::from_expr(self.0.tensor_tilt.clone())
    }

    #[getter]
    fn tensor_to_scalar(&self) -> PyExpr {
        PyExpr::from_expr(self.0.tensor_to_scalar.clone())
    }

    fn __repr__(&self) -> String {
        format!(
            "SlowRollSpectrum(scalar_tilt_minus_one={}, tensor_tilt={}, tensor_to_scalar={})",
            self.0.scalar_tilt_minus_one, self.0.tensor_tilt, self.0.tensor_to_scalar
        )
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r#"\begin{{aligned}}n_s-1&={}\\n_t&={}\\r&={}\end{{aligned}}"#,
            latex(&self.0.scalar_tilt_minus_one),
            latex(&self.0.tensor_tilt),
            latex(&self.0.tensor_to_scalar)
        ))
    }
}

/// The gauge-invariant potential equation for one adiabatic perfect fluid.
#[pyfunction]
fn flat_fluid_potential(
    py: Python<'_>,
    k_squared: Scalar,
    adiabatic_sound_speed_squared: Scalar,
    conformal_hubble: Scalar,
    hubble_prime: Scalar,
) -> PySecondOrderOde {
    PySecondOrderOde(py.detach(move || {
        rust_flat_fluid_potential(
            &k_squared.0,
            &adiabatic_sound_speed_squared.0,
            &conformal_hubble.0,
            &hubble_prime.0,
        )
    }))
}

/// The Mukhanov-Sasaki operator for `v = z R` on a flat FLRW background.
#[pyfunction]
fn mukhanov_sasaki(
    py: Python<'_>,
    k: Scalar,
    sound_speed_squared: Scalar,
    z: Scalar,
    z_second: Scalar,
) -> PyResult<PySecondOrderOde> {
    py.detach(move || rust_mukhanov_sasaki(&k.0, &sound_speed_squared.0, &z.0, &z_second.0))
        .map(PySecondOrderOde)
        .map_err(symrs_error)
}

/// First-order slow-roll scalar and tensor spectra.
#[pyfunction]
fn slow_roll_spectrum(
    py: Python<'_>,
    epsilon_one: Scalar,
    epsilon_two: Scalar,
) -> PySlowRollSpectrum {
    PySlowRollSpectrum(py.detach(move || rust_slow_roll_spectrum(&epsilon_one.0, &epsilon_two.0)))
}
