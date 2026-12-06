//! Exact VPT2 on mass-weighted normal modes, with cubic Fermi-pair reports.

use std::collections::BTreeMap;

use pyo3::prelude::*;
use symrs::Expr;
use symrs_amo_optics::amo::vibrational::vpt2::{
    AnharmonicConstants as NativeConstants, FermiResonance as NativeResonance, ForceConstant,
    ResonanceTreatment, Vpt2 as NativeVpt2, Vpt2Energy as NativeEnergy, Vpt2Limits,
};

use crate::coerce::{Scalar, items, rational};
use crate::core::PyExpr;
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Vpt2>()?;
    module.add_class::<Vpt2Energy>()?;
    module.add_class::<AnharmonicConstants>()?;
    module.add_class::<FermiResonance>()
}

/// Cubic/quartic force field on mass-weighted normal coordinates with ℏ = 1.
/// Frequencies must be positive exact rational constants. Each force constant
/// is (mode indices, derivative); supply each cubic or quartic index multiset once.
#[pyclass(frozen, module = "symrs.amo_optics.vibrational")]
struct Vpt2(NativeVpt2);

#[pymethods]
impl Vpt2 {
    #[new]
    #[pyo3(signature = (frequencies, constants, *, max_modes=None, max_force_constants=None, max_ladder_steps=None))]
    fn new(
        py: Python<'_>,
        frequencies: &Bound<'_, PyAny>,
        constants: Vec<(Vec<usize>, Scalar)>,
        max_modes: Option<usize>,
        max_force_constants: Option<usize>,
        max_ladder_steps: Option<usize>,
    ) -> PyResult<Self> {
        let frequencies = items(frequencies)?
            .map(|value| rational(&value?))
            .collect::<PyResult<_>>()?;
        let mut limits = Vpt2Limits::default();
        if let Some(count) = max_modes {
            limits = limits.with_max_modes(count);
        }
        if let Some(count) = max_force_constants {
            limits = limits.with_max_force_constants(count);
        }
        if let Some(count) = max_ladder_steps {
            limits = limits.with_max_ladder_steps(count);
        }
        py.detach(|| {
            let constants = constants
                .into_iter()
                .map(|(modes, derivative)| ForceConstant {
                    modes,
                    derivative: derivative.0,
                })
                .collect::<Vec<_>>();
            NativeVpt2::new(frequencies, &constants, limits)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    /// Direct energy corrections. With no tolerance, a coupled exact degeneracy is an error.
    /// Otherwise omit and report cubic pairs within the inclusive exact rational tolerance.
    #[pyo3(signature = (occupations, *, max_detuning=None))]
    fn energy(
        &self,
        py: Python<'_>,
        occupations: Vec<u16>,
        max_detuning: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vpt2Energy> {
        let treatment = resonance_treatment(max_detuning)?;
        py.detach(|| self.0.energy(&occupations, &treatment))
            .map(Vpt2Energy)
            .map_err(symrs_error)
    }

    /// Extract upper-triangular anharmonic constants and report any omitted Fermi pairs.
    /// These are deperturbed diagonal coefficients, not coupled polyad eigenvalues.
    #[pyo3(signature = (*, max_detuning=None))]
    fn constants(
        &self,
        py: Python<'_>,
        max_detuning: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<AnharmonicConstants> {
        let treatment = resonance_treatment(max_detuning)?;
        py.detach(|| self.0.constants(&treatment))
            .map(AnharmonicConstants)
            .map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "VPT2 force field",
            "Mass-weighted normal coordinates (ℏ = 1)",
            &[],
        )
    }

    fn __repr__(&self) -> &'static str {
        "Vpt2()"
    }
}

/// Second-order cubic and first-order quartic corrections to one occupation state.
#[pyclass(frozen, module = "symrs.amo_optics.vibrational")]
struct Vpt2Energy(NativeEnergy);

#[pymethods]
impl Vpt2Energy {
    #[getter]
    fn cubic_second_order(&self) -> PyExpr {
        PyExpr::from_expr(self.0.cubic_second_order.clone())
    }

    #[getter]
    fn quartic_first_order(&self) -> PyExpr {
        PyExpr::from_expr(self.0.quartic_first_order.clone())
    }

    #[getter]
    fn resonances(&self) -> Vec<FermiResonance> {
        self.0
            .resonances
            .iter()
            .cloned()
            .map(FermiResonance)
            .collect()
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "VPT2 energy corrections",
            "Anharmonic diagonal",
            &[
                ("Cubic, second order", self.0.cubic_second_order.to_string()),
                (
                    "Quartic, first order",
                    self.0.quartic_first_order.to_string(),
                ),
                ("Omitted Fermi pairs", self.0.resonances.len().to_string()),
            ],
        )
    }

    fn __repr__(&self) -> String {
        format!("Vpt2Energy(resonances={})", self.0.resonances.len())
    }
}

/// Upper-triangular χ coefficients, ground correction, and Fermi pairs.
#[pyclass(frozen, module = "symrs.amo_optics.vibrational")]
struct AnharmonicConstants(NativeConstants);

#[pymethods]
impl AnharmonicConstants {
    #[getter]
    fn chi(&self) -> BTreeMap<(usize, usize), PyExpr> {
        self.0
            .chi
            .iter()
            .map(|(&indices, value)| (indices, PyExpr::from_expr(value.clone())))
            .collect()
    }

    #[getter]
    fn ground_correction(&self) -> PyExpr {
        PyExpr::from_expr(self.0.ground_correction.clone())
    }

    #[getter]
    fn resonances(&self) -> Vec<FermiResonance> {
        self.0
            .resonances
            .iter()
            .cloned()
            .map(FermiResonance)
            .collect()
    }

    fn _repr_html_(&self) -> String {
        let summary = html::card(
            "Anharmonic constants",
            "Upper-triangular χ",
            &[
                ("Ground correction", self.0.ground_correction.to_string()),
                ("Omitted Fermi pairs", self.0.resonances.len().to_string()),
            ],
        );
        let rows = self
            .0
            .chi
            .iter()
            .map(|((i, j), value)| vec![i.to_string(), j.to_string(), value.to_string()])
            .collect::<Vec<_>>();
        format!("{summary}{}", html::table(&["i", "j", "χ"], &rows))
    }

    fn __repr__(&self) -> String {
        format!(
            "AnharmonicConstants(entries={}, resonances={})",
            self.0.chi.len(),
            self.0.resonances.len()
        )
    }
}

/// A cubic Fermi pair omitted by the chosen deperturbation threshold.
#[pyclass(frozen, module = "symrs.amo_optics.vibrational")]
struct FermiResonance(NativeResonance);

#[pymethods]
impl FermiResonance {
    /// The two occupation states, lexicographically ordered.
    #[getter]
    fn states(&self) -> (Vec<u16>, Vec<u16>) {
        let [first, second] = &self.0.states;
        (first.clone(), second.clone())
    }

    #[getter]
    fn absolute_detuning(&self) -> PyExpr {
        PyExpr::from_expr(Expr::from_normalized_rational(
            self.0.absolute_detuning.clone(),
        ))
    }

    #[getter]
    fn coupling_squared(&self) -> PyExpr {
        PyExpr::from_expr(self.0.coupling_squared.clone())
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Fermi resonance",
            "Cubic-connected occupation pair",
            &[
                ("States", format!("{:?}", self.0.states)),
                ("Absolute detuning", self.0.absolute_detuning.to_string()),
                ("Squared coupling", self.0.coupling_squared.to_string()),
            ],
        )
    }

    fn __repr__(&self) -> String {
        format!("FermiResonance(states={:?})", self.0.states)
    }
}

fn resonance_treatment(max_detuning: Option<&Bound<'_, PyAny>>) -> PyResult<ResonanceTreatment> {
    match max_detuning {
        None => Ok(ResonanceTreatment::RejectExact),
        Some(tolerance) => Ok(ResonanceTreatment::Deperturb {
            max_detuning: rational(tolerance)?,
        }),
    }
}
