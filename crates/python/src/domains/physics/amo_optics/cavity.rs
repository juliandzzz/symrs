//! Driven cavity evolution in the Wigner representation.

use pyo3::prelude::*;
use symrs_amo_optics::qoptics::cavity::{
    self, DrivenCavity as NativeCavity, JaynesCummingsWigner as NativeJaynesCummings,
};

use super::qoptics::{PhasePlane, PhaseSpaceOperator};
use crate::coerce::{Scalar, wrap_exprs};
use crate::core::PyExpr;
use crate::core::assumptions::kernel_assumptions;
use crate::core::latex::{inline_math, latex};
use crate::display::html::{card, table};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PauliComponent>()?;
    module.add_class::<DrivenCavity>()?;
    module.add_class::<JaynesCummingsWigner>()?;
    module.add_function(wrap_pyfunction!(hong_ou_mandel_coincidence, module)?)?;
    Ok(())
}

/// Atomic Pauli components in identity, X, Y, Z order.
#[pyclass(
    eq,
    eq_int,
    from_py_object,
    frozen,
    module = "symrs.amo_optics.qoptics"
)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum PauliComponent {
    Identity,
    X,
    Y,
    Z,
}

/// A driven single-mode cavity with thermal damping.
#[pyclass(frozen, module = "symrs.amo_optics.qoptics")]
struct DrivenCavity(NativeCavity);

#[pymethods]
impl DrivenCavity {
    #[new]
    fn new(
        detuning: Scalar,
        loss_rate: Scalar,
        occupation: Scalar,
        drive: [Scalar; 2],
    ) -> PyResult<Self> {
        NativeCavity::new(
            detuning.0,
            loss_rate.0,
            occupation.0,
            drive.map(|value| value.0),
        )
        .map(Self)
        .map_err(symrs_error)
    }

    fn kerr_wigner(
        &self,
        py: Python<'_>,
        plane: &PhasePlane,
        kerr: Scalar,
    ) -> PyResult<PhaseSpaceOperator> {
        py.detach(|| self.0.kerr_wigner(&plane.0, &kerr.0))
            .map(PhaseSpaceOperator)
            .map_err(symrs_error)
    }

    fn kerr_fokker_planck(
        &self,
        py: Python<'_>,
        plane: &PhasePlane,
        kerr: Scalar,
    ) -> PyResult<PhaseSpaceOperator> {
        py.detach(|| self.0.kerr_fokker_planck(&plane.0, &kerr.0))
            .map(PhaseSpaceOperator)
            .map_err(symrs_error)
    }

    fn jaynes_cummings(
        &self,
        py: Python<'_>,
        plane: &PhasePlane,
        atomic_detuning: Scalar,
        coupling: Scalar,
    ) -> PyResult<JaynesCummingsWigner> {
        py.detach(|| {
            self.0
                .jaynes_cummings(&plane.0, &atomic_detuning.0, &coupling.0)
        })
        .map(JaynesCummingsWigner)
        .map_err(symrs_error)
    }

    /// Return ((lower, upper), excited-state survival probability) in a resonant excitation manifold.
    /// The cavity must be lossless and undriven, and excitation must be at least one.
    /// The atomic and cavity detunings are equal, and detuning, coupling, and time are real.
    #[pyo3(signature = (coupling, time, excitation=1))]
    fn jaynes_cummings_dressed(
        &self,
        coupling: Scalar,
        time: Scalar,
        excitation: u32,
    ) -> PyResult<((PyExpr, PyExpr), PyExpr)> {
        let (detuning, _, _, _) = self.0.parameters();
        let facts = kernel_assumptions(None, [detuning, &coupling.0, &time.0])?;
        self.0
            .jaynes_cummings_dressed(&coupling.0, &time.0, excitation, &facts)
            .map(|([lower, upper], survival)| {
                (
                    (PyExpr::from_expr(lower), PyExpr::from_expr(upper)),
                    PyExpr::from_expr(survival),
                )
            })
            .map_err(symrs_error)
    }

    fn susceptibility(&self, frequency: Scalar) -> PyResult<PyExpr> {
        self.0
            .susceptibility(&frequency.0)
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn reflection(&self, frequency: Scalar, external_loss: Scalar) -> PyResult<PyExpr> {
        self.0
            .reflection(&frequency.0, &external_loss.0)
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    fn _repr_latex_(&self) -> String {
        let (detuning, loss_rate, occupation, [real, imaginary]) = self.0.parameters();
        inline_math(&format!(
            r"\begin{{aligned}}\Delta &= {}\\ \kappa &= {}\\ \bar{{n}} &= {}\\ \epsilon &= {}\end{{aligned}}",
            latex(detuning),
            latex(loss_rate),
            latex(occupation),
            super::complex_latex(real, imaginary)
        ))
    }

    fn __repr__(&self) -> &'static str {
        "DrivenCavity()"
    }
}

/// Jaynes–Cummings–Lindblad generator blocks in the atomic Pauli basis.
#[pyclass(frozen, module = "symrs.amo_optics.qoptics")]
struct JaynesCummingsWigner(NativeJaynesCummings);

#[pymethods]
impl JaynesCummingsWigner {
    fn generator(&self, output: PauliComponent, input: PauliComponent) -> PhaseSpaceOperator {
        PhaseSpaceOperator(self.0.generator(output.into(), input.into()).clone())
    }

    fn apply(&self, py: Python<'_>, components: [Scalar; 4]) -> PyResult<Vec<PyExpr>> {
        let components = components.map(|value| value.0);
        py.detach(|| self.0.apply(&components))
            .map(wrap_exprs)
            .map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        use cavity::PauliComponent::{Identity, X, Y, Z};
        let components = [Identity, X, Y, Z];
        let labels = ["I", "σx", "σy", "σz"];
        let rows: Vec<_> = (0..components.len())
            .map(|out| {
                std::iter::once(labels[out].to_owned())
                    .chain(components.map(|input| {
                        let operator = self.0.generator(components[out], input);
                        if operator.terms().len() == 0 {
                            "—".to_owned()
                        } else {
                            operator.order().to_string()
                        }
                    }))
                    .collect()
            })
            .collect();
        card(
            "Jaynes–Cummings Wigner generator",
            "Differential order of each output ← input block",
            &[("Components", components.len().to_string())],
        ) + &table(&["Output / input", "I", "σx", "σy", "σz"], &rows)
    }

    fn __repr__(&self) -> &'static str {
        "JaynesCummingsWigner()"
    }
}

/// Two-photon coincidence for a complex wavepacket overlap.
#[pyfunction]
fn hong_ou_mandel_coincidence(overlap: [Scalar; 2]) -> PyResult<PyExpr> {
    let [real, imaginary] = overlap;
    cavity::hong_ou_mandel_coincidence([&real.0, &imaginary.0])
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

impl From<PauliComponent> for cavity::PauliComponent {
    fn from(value: PauliComponent) -> Self {
        match value {
            PauliComponent::Identity => Self::Identity,
            PauliComponent::X => Self::X,
            PauliComponent::Y => Self::Y,
            PauliComponent::Z => Self::Z,
        }
    }
}
