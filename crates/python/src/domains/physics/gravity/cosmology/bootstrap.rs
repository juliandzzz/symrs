//! Primordial wavefunction coefficients, bispectrum templates, and equal-time correlators.

use pyo3::prelude::*;
use symrs::Expr;
use symrs_gravity::cosmology::bootstrap::equal_time::{
    BoundaryExchange as NativeBoundaryExchange, connected_bispectrum as rust_connected_bispectrum,
    connected_trispectrum as rust_connected_trispectrum, power_spectrum as rust_power_spectrum,
};
use symrs_gravity::cosmology::bootstrap::{
    BispectrumTemplate, ScalarInteraction, TotalEnergyPole,
    leading_total_energy_pole as rust_leading_total_energy_pole,
    maldacena_squeezed_bispectrum as rust_maldacena_squeezed_bispectrum,
    maldacena_squeezed_local_f_nl as rust_maldacena_squeezed_local_f_nl,
};

use super::expression_array;
use crate::coerce::{Scalar, Variable, items};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyScalarInteraction>()?;
    module.add_class::<PyBispectrumTemplate>()?;
    module.add_class::<PyBoundaryExchange>()?;
    module.add_class::<PyTotalEnergyPole>()?;
    module.add_function(wrap_pyfunction!(power_spectrum, module)?)?;
    module.add_function(wrap_pyfunction!(connected_bispectrum, module)?)?;
    module.add_function(wrap_pyfunction!(connected_trispectrum, module)?)?;
    module.add_function(wrap_pyfunction!(leading_total_energy_pole, module)?)?;
    module.add_function(wrap_pyfunction!(maldacena_squeezed_bispectrum, module)?)?;
    module.add_function(wrap_pyfunction!(maldacena_squeezed_local_f_nl, module)?)?;
    Ok(())
}

/// A tree-level cubic spectator interaction in the Bunch-Davies state.
#[pyclass(frozen, name = "ScalarInteraction", module = "symrs.gravity.cosmology")]
struct PyScalarInteraction(ScalarInteraction);

#[pymethods]
impl PyScalarInteraction {
    /// A conformally coupled cubic with Lorentzian vertex coupling g/a.
    #[staticmethod]
    fn conformal_rescaled_cubic(coupling: Scalar) -> Self {
        Self(ScalarInteraction::ConformalRescaledCubic {
            coupling: coupling.0,
        })
    }

    /// A massless minimally coupled scalar with a time-derivative cubic.
    #[staticmethod]
    fn massless_time_derivative_cubic(coupling: Scalar, hubble: Scalar) -> Self {
        Self(ScalarInteraction::MasslessTimeDerivativeCubic {
            coupling: coupling.0,
            hubble: hubble.0,
        })
    }

    #[getter]
    fn model(&self) -> &'static str {
        match &self.0 {
            ScalarInteraction::ConformalRescaledCubic { .. } => "conformal_rescaled_cubic",
            ScalarInteraction::MasslessTimeDerivativeCubic { .. } => {
                "massless_time_derivative_cubic"
            }
        }
    }

    #[getter]
    fn coupling(&self) -> PyExpr {
        match &self.0 {
            ScalarInteraction::ConformalRescaledCubic { coupling }
            | ScalarInteraction::MasslessTimeDerivativeCubic { coupling, .. } => {
                PyExpr::from_expr(coupling.clone())
            }
        }
    }

    #[getter]
    fn hubble(&self) -> Option<PyExpr> {
        match &self.0 {
            ScalarInteraction::ConformalRescaledCubic { .. } => None,
            ScalarInteraction::MasslessTimeDerivativeCubic { hubble, .. } => {
                Some(PyExpr::from_expr(hubble.clone()))
            }
        }
    }

    /// The three-point coefficient at tree level.
    fn psi3(&self, py: Python<'_>, momenta: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        let momenta = expression_array::<3>(momenta, "momenta")?;
        py.detach(|| self.0.psi3([&momenta[0], &momenta[1], &momenta[2]]))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    /// The four-point exchange coefficient in the partition left | right.
    fn psi4_exchange_channel(
        &self,
        py: Python<'_>,
        left: &Bound<'_, PyAny>,
        right: &Bound<'_, PyAny>,
        s: Scalar,
    ) -> PyResult<PyExpr> {
        let left = expression_array::<2>(left, "left")?;
        let right = expression_array::<2>(right, "right")?;
        py.detach(|| {
            self.0
                .psi4_exchange_channel([&left[0], &left[1]], [&right[0], &right[1]], &s.0)
        })
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
    }

    /// Sum over the three exchange partitions.
    fn psi4_exchange(
        &self,
        py: Python<'_>,
        momenta: &Bound<'_, PyAny>,
        internal_momenta: &Bound<'_, PyAny>,
    ) -> PyResult<PyExpr> {
        let momenta = expression_array::<4>(momenta, "momenta")?;
        let internal_momenta = expression_array::<3>(internal_momenta, "internal_momenta")?;
        py.detach(|| {
            self.0.psi4_exchange(
                [&momenta[0], &momenta[1], &momenta[2], &momenta[3]],
                [
                    &internal_momenta[0],
                    &internal_momenta[1],
                    &internal_momenta[2],
                ],
            )
        })
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
    }

    /// The stripped flat-space cubic amplitude in the all-incoming convention.
    fn flat_space_cubic_amplitude(
        &self,
        py: Python<'_>,
        energies: &Bound<'_, PyAny>,
    ) -> PyResult<PyExpr> {
        let energies = expression_array::<2>(energies, "energies")?;
        Ok(PyExpr::from_expr(py.detach(|| {
            self.0
                .flat_space_cubic_amplitude([&energies[0], &energies[1]])
        })))
    }

    /// The stripped flat-space exchange amplitude for the 12 | 34 partition.
    fn flat_space_exchange_channel_amplitude(
        &self,
        py: Python<'_>,
        energies: &Bound<'_, PyAny>,
        s: Scalar,
    ) -> PyResult<PyExpr> {
        let energies = expression_array::<3>(energies, "energies")?;
        py.detach(|| {
            self.0.flat_space_exchange_channel_amplitude(
                [&energies[0], &energies[1], &energies[2]],
                &s.0,
            )
        })
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
    }

    fn __repr__(&self) -> String {
        match &self.0 {
            ScalarInteraction::ConformalRescaledCubic { coupling } => {
                format!("ScalarInteraction.conformal_rescaled_cubic({coupling})")
            }
            ScalarInteraction::MasslessTimeDerivativeCubic { coupling, hubble } => {
                format!("ScalarInteraction.massless_time_derivative_cubic({coupling}, {hubble})")
            }
        }
    }

    fn _repr_latex_(&self) -> String {
        match &self.0 {
            ScalarInteraction::ConformalRescaledCubic { coupling } => inline_math(&format!(
                r#"\text{{Conformally coupled cubic}},\quad g={}"#,
                latex(coupling)
            )),
            ScalarInteraction::MasslessTimeDerivativeCubic { coupling, hubble } => {
                inline_math(&format!(
                    r#"\text{{Time-derivative cubic}},\quad g={},\quad H={}"#,
                    latex(coupling),
                    latex(hubble)
                ))
            }
        }
    }
}

/// Primordial bispectrum templates in the curvature convention.
#[pyclass(
    eq,
    eq_int,
    from_py_object,
    frozen,
    name = "BispectrumTemplate",
    module = "symrs.gravity.cosmology"
)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PyBispectrumTemplate {
    Local,
    Equilateral,
    Orthogonal,
}

impl From<PyBispectrumTemplate> for BispectrumTemplate {
    fn from(value: PyBispectrumTemplate) -> Self {
        match value {
            PyBispectrumTemplate::Local => Self::Local,
            PyBispectrumTemplate::Equilateral => Self::Equilateral,
            PyBispectrumTemplate::Orthogonal => Self::Orthogonal,
        }
    }
}

#[pymethods]
impl PyBispectrumTemplate {
    /// Evaluate the stripped template at three dimensional power spectra.
    fn evaluate(
        &self,
        py: Python<'_>,
        f_nl: Scalar,
        powers: &Bound<'_, PyAny>,
    ) -> PyResult<PyExpr> {
        let powers = expression_array::<3>(powers, "powers")?;
        py.detach(|| {
            BispectrumTemplate::from(*self).evaluate(&f_nl.0, [&powers[0], &powers[1], &powers[2]])
        })
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
    }

    fn __str__(&self) -> &'static str {
        match self {
            Self::Local => "Local",
            Self::Equilateral => "Equilateral",
            Self::Orthogonal => "Orthogonal",
        }
    }

    fn __repr__(&self) -> String {
        format!("BispectrumTemplate.{}", self.__str__())
    }
}

/// One boundary contraction joining two cubic vertices in a momentum partition.
#[pyclass(frozen, name = "BoundaryExchange", module = "symrs.gravity.cosmology")]
struct PyBoundaryExchange {
    left_cubic_real: Expr,
    right_cubic_real: Expr,
    internal_power: Expr,
}

#[pymethods]
impl PyBoundaryExchange {
    #[new]
    fn new(left_cubic_real: Scalar, right_cubic_real: Scalar, internal_power: Scalar) -> Self {
        Self {
            left_cubic_real: left_cubic_real.0,
            right_cubic_real: right_cubic_real.0,
            internal_power: internal_power.0,
        }
    }

    #[getter]
    fn left_cubic_real(&self) -> PyExpr {
        PyExpr::from_expr(self.left_cubic_real.clone())
    }

    #[getter]
    fn right_cubic_real(&self) -> PyExpr {
        PyExpr::from_expr(self.right_cubic_real.clone())
    }

    #[getter]
    fn internal_power(&self) -> PyExpr {
        PyExpr::from_expr(self.internal_power.clone())
    }

    fn __repr__(&self) -> String {
        "BoundaryExchange()".to_owned()
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r#"\begin{{aligned}}\operatorname{{Re}}\psi_{{3,L}}&={}\\\operatorname{{Re}}\psi_{{3,R}}&={}\\P_{{\mathrm{{int}}}}&={}\end{{aligned}}"#,
            latex(&self.left_cubic_real),
            latex(&self.right_cubic_real),
            latex(&self.internal_power)
        ))
    }
}

/// Leading Laurent term `coefficient / E^order` along total energy zero.
#[pyclass(frozen, name = "TotalEnergyPole", module = "symrs.gravity.cosmology")]
struct PyTotalEnergyPole(TotalEnergyPole);

#[pymethods]
impl PyTotalEnergyPole {
    #[getter]
    fn order(&self) -> u32 {
        self.0.order()
    }

    #[getter]
    fn coefficient(&self) -> PyExpr {
        PyExpr::from_expr(self.0.coefficient().clone())
    }

    fn __repr__(&self) -> String {
        format!(
            "TotalEnergyPole(order={}, coefficient={})",
            self.0.order(),
            self.0.coefficient()
        )
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r#"\frac{{{}}}{{E^{{{}}}}}"#,
            latex(self.0.coefficient()),
            self.0.order()
        ))
    }
}

/// The inverse Gaussian kernel `1/(2 Re psi2)`.
#[pyfunction]
fn power_spectrum(py: Python<'_>, quadratic_real: Scalar) -> PyResult<PyExpr> {
    py.detach(move || rust_power_spectrum(&quadratic_real.0))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// The connected tree bispectrum of `log Psi = -sum psi_n phi^n/n!`.
#[pyfunction]
fn connected_bispectrum(
    py: Python<'_>,
    external_power: &Bound<'_, PyAny>,
    cubic_real: Scalar,
) -> PyResult<PyExpr> {
    let external_power = expression_array::<3>(external_power, "external_power")?;
    let cubic_real = cubic_real.0;
    Ok(PyExpr::from_expr(py.detach(move || {
        rust_connected_bispectrum(
            [&external_power[0], &external_power[1], &external_power[2]],
            &cubic_real,
        )
    })))
}

/// The connected tree trispectrum including one boundary contraction per channel.
#[pyfunction]
fn connected_trispectrum(
    py: Python<'_>,
    external_power: &Bound<'_, PyAny>,
    quartic_real: Scalar,
    exchanges: &Bound<'_, PyAny>,
) -> PyResult<PyExpr> {
    let external_power = expression_array::<4>(external_power, "external_power")?;
    let mut channels = Vec::new();
    for exchange in items(exchanges)? {
        let exchange = exchange?;
        let exchange = exchange.extract::<PyRef<'_, PyBoundaryExchange>>()?;
        channels.push((
            exchange.left_cubic_real.clone(),
            exchange.right_cubic_real.clone(),
            exchange.internal_power.clone(),
        ));
    }
    let quartic_real = quartic_real.0;
    Ok(PyExpr::from_expr(py.detach(move || {
        let channels = channels
            .iter()
            .map(|(left, right, internal)| NativeBoundaryExchange {
                left_cubic_real: left,
                right_cubic_real: right,
                internal_power: internal,
            });
        rust_connected_trispectrum(
            [
                &external_power[0],
                &external_power[1],
                &external_power[2],
                &external_power[3],
            ],
            &quartic_real,
            channels,
        )
    })))
}

/// The leading Laurent pole of a rational expression in an independent energy.
#[pyfunction]
fn leading_total_energy_pole(
    py: Python<'_>,
    expression: Scalar,
    energy: Variable,
) -> PyResult<Option<PyTotalEnergyPole>> {
    py.detach(move || rust_leading_total_energy_pole(&expression.0, &energy.0))
        .map(|pole| pole.map(PyTotalEnergyPole))
        .map_err(symrs_error)
}

/// The leading squeezed bispectrum of a single-clock attractor.
#[pyfunction]
fn maldacena_squeezed_bispectrum(
    py: Python<'_>,
    long_power: Scalar,
    short_power: Scalar,
    short_spectral_index: Scalar,
) -> PyExpr {
    PyExpr::from_expr(py.detach(move || {
        rust_maldacena_squeezed_bispectrum(&long_power.0, &short_power.0, &short_spectral_index.0)
    }))
}

/// The local-template amplitude matching the squeezed consistency relation.
#[pyfunction]
fn maldacena_squeezed_local_f_nl(py: Python<'_>, short_spectral_index: Scalar) -> PyExpr {
    PyExpr::from_expr(
        py.detach(move || rust_maldacena_squeezed_local_f_nl(&short_spectral_index.0)),
    )
}
