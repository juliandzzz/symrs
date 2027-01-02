//! Ideal and resistive MHD and axisymmetric equilibria.

use pyo3::prelude::*;
use symrs::Expr;
use symrs_continuum::fluids as f;

use super::{FluidResiduals, FluidState, Geometry, conservation::LocalBalance};
use crate::coerce::{Scalar, expressions};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex};
use crate::display::html::card;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<MhdResiduals>()?;
    module.add_class::<SolovevParameters>()?;
    module.add_class::<SolovevEquilibrium>()?;
    module.add_function(wrap_pyfunction!(mhd_residuals, module)?)?;
    module.add_function(wrap_pyfunction!(ideal_gas_mhd_energy_balance, module)?)?;
    module.add_function(wrap_pyfunction!(grad_shafranov_residual, module)?)?;
    module.add_function(wrap_pyfunction!(solovev, module)?)?;
    Ok(())
}

/// Fluid, induction, and magnetic divergence residuals.
#[pyclass(frozen, module = "symrs.continuum.fluids")]
struct MhdResiduals(f::MhdResiduals);

#[pymethods]
impl MhdResiduals {
    #[getter]
    fn fluid(&self) -> FluidResiduals {
        FluidResiduals(self.0.fluid.clone())
    }

    #[getter]
    fn induction(&self) -> Vec<PyExpr> {
        expressions(self.0.induction.clone())
    }

    #[getter]
    fn magnetic_divergence(&self) -> PyExpr {
        PyExpr::from_expr(self.0.magnetic_divergence.clone())
    }

    fn is_zero(&self) -> bool {
        self.0.is_zero()
    }

    fn _repr_html_(&self) -> String {
        card(
            "MHD residuals",
            "Exact residual test",
            &[
                (
                    "Status",
                    if self.0.is_zero() {
                        "All residuals zero"
                    } else {
                        "Nonzero or unresolved"
                    }
                    .into(),
                ),
                (
                    "Magnetic divergence",
                    self.0.magnetic_divergence.to_string(),
                ),
                (
                    "Induction",
                    self.0
                        .induction
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join(", "),
                ),
            ],
        )
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.0)
    }
}

/// Parameters of a static Solovev equilibrium with an elliptic magnetic axis.
#[pyclass(frozen, module = "symrs.continuum.fluids")]
struct SolovevParameters {
    axis_radius: Expr,
    axis_height: Expr,
    radial_flux_coefficient: Expr,
    vertical_flux_coefficient: Expr,
    axis_pressure: Expr,
    axis_toroidal_function: Expr,
    permeability: Expr,
}

#[pymethods]
impl SolovevParameters {
    #[new]
    fn new(
        axis_radius: Scalar,
        axis_height: Scalar,
        radial_flux_coefficient: Scalar,
        vertical_flux_coefficient: Scalar,
        axis_pressure: Scalar,
        axis_toroidal_function: Scalar,
        permeability: Scalar,
    ) -> Self {
        Self {
            axis_radius: axis_radius.0,
            axis_height: axis_height.0,
            radial_flux_coefficient: radial_flux_coefficient.0,
            vertical_flux_coefficient: vertical_flux_coefficient.0,
            axis_pressure: axis_pressure.0,
            axis_toroidal_function: axis_toroidal_function.0,
            permeability: permeability.0,
        }
    }

    #[getter]
    fn axis_radius(&self) -> PyExpr {
        PyExpr::from_expr(self.axis_radius.clone())
    }

    #[getter]
    fn axis_height(&self) -> PyExpr {
        PyExpr::from_expr(self.axis_height.clone())
    }

    #[getter]
    fn radial_flux_coefficient(&self) -> PyExpr {
        PyExpr::from_expr(self.radial_flux_coefficient.clone())
    }

    #[getter]
    fn vertical_flux_coefficient(&self) -> PyExpr {
        PyExpr::from_expr(self.vertical_flux_coefficient.clone())
    }

    #[getter]
    fn axis_pressure(&self) -> PyExpr {
        PyExpr::from_expr(self.axis_pressure.clone())
    }

    #[getter]
    fn axis_toroidal_function(&self) -> PyExpr {
        PyExpr::from_expr(self.axis_toroidal_function.clone())
    }

    #[getter]
    fn permeability(&self) -> PyExpr {
        PyExpr::from_expr(self.permeability.clone())
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\begin{{aligned}}R_0 &= {}\\ Z_0 &= {}\\ p_0 &= {}\\ F_0 &= {}\\ \mu &= {}\end{{aligned}}",
            latex(&self.axis_radius),
            latex(&self.axis_height),
            latex(&self.axis_pressure),
            latex(&self.axis_toroidal_function),
            latex(&self.permeability)
        ))
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.as_rust())
    }
}

/// Poloidal flux, pressure, magnetic field, and on-axis observables.
#[pyclass(frozen, module = "symrs.continuum.fluids")]
struct SolovevEquilibrium(f::SolovevEquilibrium);

#[pymethods]
impl SolovevEquilibrium {
    #[getter]
    fn poloidal_flux(&self) -> PyExpr {
        PyExpr::from_expr(self.0.poloidal_flux.clone())
    }

    #[getter]
    fn pressure(&self) -> PyExpr {
        PyExpr::from_expr(self.0.pressure.clone())
    }

    #[getter]
    fn toroidal_function(&self) -> PyExpr {
        PyExpr::from_expr(self.0.toroidal_function.clone())
    }

    #[getter]
    fn magnetic_field(&self) -> Vec<PyExpr> {
        expressions(self.0.magnetic_field.clone())
    }

    #[getter]
    fn pressure_prime(&self) -> PyExpr {
        PyExpr::from_expr(self.0.pressure_prime.clone())
    }

    #[getter]
    fn toroidal_times_prime(&self) -> PyExpr {
        PyExpr::from_expr(self.0.toroidal_times_prime.clone())
    }

    #[getter]
    fn safety_factor_axis(&self) -> PyExpr {
        PyExpr::from_expr(self.0.safety_factor_axis.clone())
    }

    #[getter]
    fn beta_axis(&self) -> PyExpr {
        PyExpr::from_expr(self.0.beta_axis.clone())
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\begin{{aligned}}\psi &= {}\\ p &= {}\\ F &= {}\\ q_\mathrm{{axis}} &= {}\\ \beta_\mathrm{{axis}} &= {}\end{{aligned}}",
            latex(&self.0.poloidal_flux),
            latex(&self.0.pressure),
            latex(&self.0.toroidal_function),
            latex(&self.0.safety_factor_axis),
            latex(&self.0.beta_axis)
        ))
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.0)
    }
}

/// Form MHD residuals. Omit diffusivity for ideal flux freezing.
#[pyfunction]
#[pyo3(signature = (geometry, state, magnetic_field, permeability, *, diffusivity=None))]
fn mhd_residuals(
    geometry: &Geometry,
    state: &FluidState,
    magnetic_field: [Scalar; 3],
    permeability: Scalar,
    diffusivity: Option<Scalar>,
) -> PyResult<MhdResiduals> {
    f::mhd_residuals(
        &geometry.0,
        state.as_rust(),
        &magnetic_field.map(|x| x.0),
        &permeability.0,
        magnetic_transport(diffusivity.as_ref()),
    )
    .map(MhdResiduals)
    .map_err(symrs_error)
}

/// Form the total energy balance for ideal-gas MHD with optional magnetic diffusivity.
#[pyfunction]
#[pyo3(signature = (geometry, state, magnetic_field, permeability, *, diffusivity=None))]
fn ideal_gas_mhd_energy_balance(
    geometry: &Geometry,
    state: &FluidState,
    magnetic_field: [Scalar; 3],
    permeability: Scalar,
    diffusivity: Option<Scalar>,
) -> PyResult<LocalBalance> {
    f::ideal_gas_mhd_energy_balance(
        &geometry.0,
        state.as_rust(),
        &magnetic_field.map(|x| x.0),
        &permeability.0,
        magnetic_transport(diffusivity.as_ref()),
    )
    .map(LocalBalance)
    .map_err(symrs_error)
}

/// Form the static Grad–Shafranov residual from flux and profile derivatives.
#[pyfunction]
fn grad_shafranov_residual(
    geometry: &Geometry,
    psi: Scalar,
    pressure_prime: Scalar,
    toroidal_times_prime: Scalar,
    permeability: Scalar,
) -> PyResult<PyExpr> {
    f::grad_shafranov_residual(
        &geometry.0,
        &psi.0,
        &pressure_prime.0,
        &toroidal_times_prime.0,
        &permeability.0,
    )
    .map(PyExpr::from_expr)
    .map_err(symrs_error)
}

/// Build the closed-form static Solovev equilibrium.
#[pyfunction]
fn solovev(geometry: &Geometry, parameters: &SolovevParameters) -> PyResult<SolovevEquilibrium> {
    f::solovev(&geometry.0, parameters.as_rust())
        .map(SolovevEquilibrium)
        .map_err(symrs_error)
}

impl SolovevParameters {
    fn as_rust(&self) -> f::SolovevParameters<'_> {
        f::SolovevParameters {
            axis_radius: &self.axis_radius,
            axis_height: &self.axis_height,
            radial_flux_coefficient: &self.radial_flux_coefficient,
            vertical_flux_coefficient: &self.vertical_flux_coefficient,
            axis_pressure: &self.axis_pressure,
            axis_toroidal_function: &self.axis_toroidal_function,
            permeability: &self.permeability,
        }
    }
}

fn magnetic_transport(diffusivity: Option<&Scalar>) -> f::MagneticTransport<'_> {
    match diffusivity {
        Some(value) => f::MagneticTransport::Resistive {
            diffusivity: &value.0,
        },
        None => f::MagneticTransport::Ideal,
    }
}
