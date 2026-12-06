//! Exact transition-state formulas, Eckart tunnelling, and microcanonical counting.

use num_bigint::BigUint;
use pyo3::prelude::*;
use symrs::Expr;
use symrs_amo_optics::amo::vibrational::kinetics::{
    self, EckartBarrier as NativeBarrier, EckartThermalIntegral as NativeIntegral,
    StateCountLimits, StateCounts as NativeCounts,
};

use crate::coerce::{Scalar, Variable, rational};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex, rational_latex};
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<EckartBarrier>()?;
    module.add_class::<EckartThermalIntegral>()?;
    module.add_class::<StateCounts>()?;
    module.add_function(wrap_pyfunction!(eyring_tst, module)?)?;
    module.add_function(wrap_pyfunction!(wigner_correction, module)?)?;
    module.add_function(wrap_pyfunction!(rrkm_rate, module)?)?;
    module.add_function(wrap_pyfunction!(beyer_swinehart, module)?)?;
    module.add_function(wrap_pyfunction!(rrkm_on_grid, module)?)
}

/// Eyring rate κ (k_B T/h) exp(−ΔG‡/(k_B T)). Pass transmission=1 for classical TST.
#[pyfunction]
fn eyring_tst(
    py: Python<'_>,
    thermal_energy: Scalar,
    planck: Scalar,
    activation_gibbs: Scalar,
    transmission: Scalar,
) -> PyResult<PyExpr> {
    py.detach(|| {
        kinetics::eyring_tst(
            &thermal_energy.0,
            &planck.0,
            &activation_gibbs.0,
            &transmission.0,
        )
    })
    .map(PyExpr::from_expr)
    .map_err(symrs_error)
}

/// Leading high-temperature Wigner correction for nonnegative ℏ|ω‡| and positive k_B T.
#[pyfunction]
fn wigner_correction(
    py: Python<'_>,
    imaginary_quantum: Scalar,
    thermal_energy: Scalar,
) -> PyResult<PyExpr> {
    py.detach(|| kinetics::wigner_correction(&imaginary_quantum.0, &thermal_energy.0))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Microcanonical RRKM rate N‡(E−E₀)/(h ρ(E)); density is states per energy unit.
#[pyfunction]
fn rrkm_rate(
    py: Python<'_>,
    transition_sum: Scalar,
    reactant_density: Scalar,
    planck: Scalar,
) -> PyResult<PyExpr> {
    py.detach(|| kinetics::rrkm_rate(&transition_sum.0, &reactant_density.0, &planck.0))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Asymmetric Eckart barrier with positive rational heights and kinetic scale ℏ²/(2 μ L²).
#[pyclass(frozen, module = "symrs.amo_optics.vibrational")]
struct EckartBarrier(NativeBarrier);

#[pymethods]
impl EckartBarrier {
    #[new]
    fn new(
        py: Python<'_>,
        forward: &Bound<'_, PyAny>,
        reverse: &Bound<'_, PyAny>,
        kinetic_scale: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let (forward, reverse, kinetic_scale) = (
            rational(forward)?,
            rational(reverse)?,
            rational(kinetic_scale)?,
        );
        py.detach(|| NativeBarrier::new(forward, reverse, kinetic_scale))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Exact transmission at rational incident energy; closed channels have zero flux.
    fn transmission(&self, py: Python<'_>, energy: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        let energy = rational(energy)?;
        py.detach(|| self.0.transmission(&energy))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    /// Symbolic open-channel formula with its real-domain conditions attached.
    fn transmission_open(&self, py: Python<'_>, energy: Scalar) -> PyResult<PyExpr> {
        py.detach(|| self.0.transmission_open(&energy.0))
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    /// Form the exact unevaluated thermal integral with a fresh energy variable.
    fn thermal_integral(
        &self,
        py: Python<'_>,
        thermal_energy: Scalar,
        energy: Variable,
    ) -> PyResult<EckartThermalIntegral> {
        py.detach(|| self.0.thermal_integral(&thermal_energy.0, energy.0))
            .map(EckartThermalIntegral)
            .map_err(symrs_error)
    }

    fn _repr_latex_(&self) -> String {
        inline_math(r"V = (V_f - V_r)z + (\sqrt{V_f}+\sqrt{V_r})^2z(1-z),\quad z=(1+e^{-x/L})^{-1}")
    }

    fn __repr__(&self) -> &'static str {
        "<EckartBarrier>"
    }
}

/// Unevaluated Eckart thermal correction on [lower_bound, ∞).
#[pyclass(frozen, module = "symrs.amo_optics.vibrational")]
struct EckartThermalIntegral(NativeIntegral);

#[pymethods]
impl EckartThermalIntegral {
    #[getter]
    fn energy(&self) -> PyExpr {
        PyExpr::from_expr(Expr::from(self.0.energy.clone()))
    }

    #[getter]
    fn lower_bound(&self) -> PyExpr {
        PyExpr::from_expr(Expr::from_normalized_rational(self.0.lower_bound.clone()))
    }

    #[getter]
    fn integrand(&self) -> PyExpr {
        PyExpr::from_expr(self.0.integrand.clone())
    }

    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\int_{{{}}}^{{\infty}} {}\,\mathrm{{d}}{}",
            rational_latex(&self.0.lower_bound),
            latex(&self.0.integrand),
            latex(&Expr::from(self.0.energy.clone())),
        ))
    }

    fn __repr__(&self) -> String {
        format!(
            "EckartThermalIntegral(energy={}, lower_bound={})",
            self.0.energy.name(),
            self.0.lower_bound
        )
    }
}

/// Exact integer counts by excitation-energy bin, excluding zero-point energy.
#[pyclass(frozen, module = "symrs.amo_optics.vibrational")]
struct StateCounts(NativeCounts);

#[pymethods]
impl StateCounts {
    #[getter]
    fn counts(&self, py: Python<'_>) -> Vec<BigUint> {
        py.detach(|| self.0.counts().to_vec())
    }

    /// Cumulative count through this bin inclusive; out-of-grid queries are errors.
    fn sum_through(&self, py: Python<'_>, bin: usize) -> PyResult<BigUint> {
        py.detach(|| self.0.sum_through(bin)).map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Vibrational state counts",
            "Beyer–Swinehart excitation grid",
            &[("Bins", self.0.counts().len().to_string())],
        )
    }

    fn __repr__(&self) -> String {
        format!("StateCounts(bins={})", self.0.counts().len())
    }
}

/// Count states through max_bin inclusive, with each quantum an exact positive integer bin count.
#[pyfunction]
#[pyo3(signature = (quanta, max_bin, *, max_bins=None, max_updates=None))]
fn beyer_swinehart(
    py: Python<'_>,
    quanta: Vec<usize>,
    max_bin: usize,
    max_bins: Option<usize>,
    max_updates: Option<usize>,
) -> PyResult<StateCounts> {
    let mut limits = StateCountLimits::default();
    if let Some(count) = max_bins {
        limits = limits.with_max_bins(count);
    }
    if let Some(count) = max_updates {
        limits = limits.with_max_updates(count);
    }
    py.detach(|| kinetics::beyer_swinehart(&quanta, max_bin, limits))
        .map(StateCounts)
        .map_err(symrs_error)
}

/// RRKM on a common energy grid, with reactant shell count divided by bin width.
#[pyfunction]
fn rrkm_on_grid(
    py: Python<'_>,
    reactant: &StateCounts,
    transition: &StateCounts,
    energy_bin: usize,
    threshold_bin: usize,
    bin_width: Scalar,
    planck: Scalar,
) -> PyResult<PyExpr> {
    py.detach(|| {
        kinetics::rrkm_on_grid(
            &reactant.0,
            &transition.0,
            energy_bin,
            threshold_bin,
            &bin_width.0,
            &planck.0,
        )
    })
    .map(PyExpr::from_expr)
    .map_err(symrs_error)
}
