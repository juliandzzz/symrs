//! Euler and Navier–Stokes equations on Cartesian and cylindrical charts.

use pyo3::prelude::*;
use symrs::Expr;
use symrs_continuum::fluids as f;

use crate::coerce::{Scalar, expressions};
use crate::core::PyExpr;
use crate::core::latex::bmatrix;
use crate::core::latex::{inline_math, latex, symbol_latex};
use crate::display::html::card;
use crate::support::symrs_error;

mod conservation;
mod magnetic;
mod solutions;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Geometry>()?;
    module.add_class::<PressureLaw>()?;
    module.add_class::<FluidState>()?;
    module.add_class::<Stress>()?;
    module.add_class::<FluidResiduals>()?;
    module.add_function(wrap_pyfunction!(fluid_residuals, module)?)?;
    conservation::register(module)?;
    magnetic::register(module)?;
    solutions::register(module)
}

/// An orthonormal Cartesian or axisymmetric cylindrical frame.
#[pyclass(frozen, module = "symrs.continuum.fluids")]
struct Geometry(f::Geometry);

#[pymethods]
impl Geometry {
    #[staticmethod]
    fn cartesian_2d(t: Scalar, x: Scalar, y: Scalar) -> PyResult<Self> {
        f::Geometry::cartesian_2d(&t.0, &x.0, &y.0)
            .map(Self)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn cartesian_3d(t: Scalar, x: Scalar, y: Scalar, z: Scalar) -> PyResult<Self> {
        f::Geometry::cartesian_3d(&t.0, &x.0, &y.0, &z.0)
            .map(Self)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn axisymmetric(t: Scalar, r: Scalar, z: Scalar) -> PyResult<Self> {
        f::Geometry::axisymmetric(&t.0, &r.0, &z.0)
            .map(Self)
            .map_err(symrs_error)
    }

    fn time_derivative(&self, scalar: Scalar) -> PyResult<PyExpr> {
        self.0
            .time_derivative(&scalar.0)
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn gradient(&self, scalar: Scalar) -> PyResult<Vec<PyExpr>> {
        self.0
            .gradient(&scalar.0)
            .map(expressions)
            .map_err(symrs_error)
    }

    fn divergence(&self, vector: [Scalar; 3]) -> PyResult<PyExpr> {
        self.0
            .divergence(&vector.map(|x| x.0))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn curl(&self, vector: [Scalar; 3]) -> PyResult<Vec<PyExpr>> {
        self.0
            .curl(&vector.map(|x| x.0))
            .map(expressions)
            .map_err(symrs_error)
    }

    fn advect(&self, along: [Scalar; 3], vector: [Scalar; 3]) -> PyResult<Vec<PyExpr>> {
        self.0
            .advect(&along.map(|x| x.0), &vector.map(|x| x.0))
            .map(expressions)
            .map_err(symrs_error)
    }

    fn _repr_latex_(&self) -> String {
        let coordinates = self
            .0
            .spatial_symbols()
            .map(|s| {
                s.map_or_else(
                    || r"\text{invariant}".to_owned(),
                    |s| symbol_latex(s.name()),
                )
            })
            .join(", ");
        inline_math(&format!(
            r"\text{{Time: }}{}\qquad\text{{Spatial frame: }}\left({}\right)",
            symbol_latex(self.0.time_symbol().name()),
            coordinates
        ))
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.0)
    }
}

/// Mechanical constraint or thermodynamic closure for the pressure.
#[pyclass(frozen, module = "symrs.continuum.fluids")]
#[derive(Clone, Debug)]
struct PressureLaw(PressureModel);

#[pymethods]
impl PressureLaw {
    #[staticmethod]
    fn incompressible(pressure: Scalar) -> Self {
        Self(PressureModel::Incompressible(pressure.0))
    }

    #[staticmethod]
    fn barotropic(pressure: Scalar) -> Self {
        Self(PressureModel::Barotropic(pressure.0))
    }

    #[staticmethod]
    fn ideal_gas(pressure: Scalar, gamma: Scalar) -> Self {
        Self(PressureModel::IdealGas {
            pressure: pressure.0,
            gamma: gamma.0,
        })
    }

    #[getter]
    fn pressure(&self) -> PyExpr {
        let pressure = match &self.0 {
            PressureModel::Incompressible(p)
            | PressureModel::Barotropic(p)
            | PressureModel::IdealGas { pressure: p, .. } => p,
        };
        PyExpr::from_expr(pressure.clone())
    }

    #[getter]
    fn gamma(&self) -> Option<PyExpr> {
        match &self.0 {
            PressureModel::IdealGas { gamma, .. } => Some(PyExpr::from_expr(gamma.clone())),
            _ => None,
        }
    }

    fn _repr_latex_(&self) -> String {
        let body = match &self.0 {
            PressureModel::Incompressible(p) => {
                format!(r"p={},\qquad \text{{incompressible}}", latex(p))
            }
            PressureModel::Barotropic(p) => format!(r"p={},\qquad \text{{barotropic}}", latex(p)),
            PressureModel::IdealGas { pressure, gamma } => format!(
                r"p={},\qquad\gamma={},\qquad\text{{ideal gas}}",
                latex(pressure),
                latex(gamma)
            ),
        };
        inline_math(&body)
    }

    fn __repr__(&self) -> String {
        format!("PressureLaw({:?})", self.0)
    }
}

/// The velocity field, mass density, and pressure model.
#[pyclass(frozen, module = "symrs.continuum.fluids")]
struct FluidState {
    velocity: f::Vector,
    density: Expr,
    pressure_law: PressureLaw,
}

#[pymethods]
impl FluidState {
    #[new]
    fn new(velocity: [Scalar; 3], density: Scalar, pressure_law: &PressureLaw) -> Self {
        Self {
            velocity: velocity.map(|x| x.0),
            density: density.0,
            pressure_law: pressure_law.clone(),
        }
    }

    #[getter]
    fn velocity(&self) -> Vec<PyExpr> {
        expressions(self.velocity.clone())
    }

    #[getter]
    fn density(&self) -> PyExpr {
        PyExpr::from_expr(self.density.clone())
    }

    #[getter]
    fn pressure_law(&self) -> PressureLaw {
        self.pressure_law.clone()
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\begin{{aligned}}\boldsymbol{{v}} &= {}\\ \rho &= {}\\ p &= {}\end{{aligned}}",
            vector_latex(&self.velocity),
            latex(&self.density),
            latex(&self.pressure_law.pressure().inner)
        ))
    }

    fn __repr__(&self) -> String {
        format!(
            "FluidState(velocity={:?}, density={}, pressure_law={:?})",
            self.velocity, self.density, self.pressure_law.0
        )
    }
}

/// Inviscid or Newtonian stress with dynamic shear and bulk viscosities.
#[pyclass(frozen, module = "symrs.continuum.fluids")]
struct Stress(Option<(Expr, Expr)>);

#[pymethods]
impl Stress {
    #[staticmethod]
    fn inviscid() -> Self {
        Self(None)
    }

    #[staticmethod]
    #[pyo3(signature = (shear_viscosity, bulk_viscosity=None))]
    fn newtonian(shear_viscosity: Scalar, bulk_viscosity: Option<Scalar>) -> Self {
        Self(Some((
            shear_viscosity.0,
            bulk_viscosity.map_or_else(|| Expr::integer(0), |x| x.0),
        )))
    }

    #[getter]
    fn viscosities(&self) -> Option<(PyExpr, PyExpr)> {
        let (shear, bulk) = self.0.as_ref()?;
        Some((
            PyExpr::from_expr(shear.clone()),
            PyExpr::from_expr(bulk.clone()),
        ))
    }

    fn _repr_latex_(&self) -> String {
        match &self.0 {
            Some((shear, bulk)) => inline_math(&format!(
                r"\mu = {},\qquad \zeta={}",
                latex(shear),
                latex(bulk)
            )),
            None => inline_math(r"\text{Inviscid stress}"),
        }
    }

    fn __repr__(&self) -> String {
        match &self.0 {
            Some((shear, bulk)) => format!("Stress.newtonian({shear}, {bulk})"),
            None => "Stress.inviscid()".to_owned(),
        }
    }
}

/// Left-hand sides of the continuity, momentum, and optional pressure equations.
#[pyclass(frozen, module = "symrs.continuum.fluids")]
struct FluidResiduals(f::FluidResiduals);

#[pymethods]
impl FluidResiduals {
    #[getter]
    fn continuity(&self) -> PyExpr {
        PyExpr::from_expr(self.0.continuity.clone())
    }

    #[getter]
    fn momentum(&self) -> Vec<PyExpr> {
        expressions(self.0.momentum.clone())
    }

    #[getter]
    fn pressure(&self) -> Option<PyExpr> {
        self.0.pressure.clone().map(PyExpr::from_expr)
    }

    fn is_zero(&self) -> bool {
        self.0.is_zero()
    }

    fn _repr_html_(&self) -> String {
        card(
            "Fluid residuals",
            "Continuity, momentum, and optional pressure equations",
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
                ("Continuity", self.0.continuity.to_string()),
                (
                    "Momentum",
                    self.0
                        .momentum
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join(", "),
                ),
                (
                    "Pressure",
                    self.0
                        .pressure
                        .as_ref()
                        .map_or_else(|| "Not imposed".into(), ToString::to_string),
                ),
            ],
        )
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.0)
    }
}

/// Form the inviscid or Newtonian residuals; omitted stress selects Euler.
#[pyfunction]
#[pyo3(signature = (geometry, state, stress=None))]
fn fluid_residuals(
    geometry: &Geometry,
    state: &FluidState,
    stress: Option<&Stress>,
) -> PyResult<FluidResiduals> {
    let stress = match stress.and_then(|model| model.0.as_ref()) {
        None => f::Stress::Inviscid,
        Some((shear_viscosity, bulk_viscosity)) => f::Stress::Newtonian {
            shear_viscosity,
            bulk_viscosity,
        },
    };
    f::fluid_residuals(&geometry.0, state.as_rust(), stress)
        .map(FluidResiduals)
        .map_err(symrs_error)
}

#[derive(Clone, Debug)]
enum PressureModel {
    Incompressible(Expr),
    Barotropic(Expr),
    IdealGas { pressure: Expr, gamma: Expr },
}

impl FluidState {
    fn as_rust(&self) -> f::FluidState<'_> {
        let pressure_law = match &self.pressure_law.0 {
            PressureModel::Incompressible(p) => f::PressureLaw::Incompressible(p),
            PressureModel::Barotropic(p) => f::PressureLaw::Barotropic(p),
            PressureModel::IdealGas { pressure, gamma } => {
                f::PressureLaw::IdealGas { pressure, gamma }
            }
        };
        f::FluidState {
            velocity: &self.velocity,
            density: &self.density,
            pressure_law,
        }
    }
}

fn vector_latex(vector: &f::Vector) -> String {
    bmatrix(vector.iter().map(|value| [latex(value)]))
}
