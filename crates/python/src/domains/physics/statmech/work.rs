//! Exact harmonic and two-level work distributions.

use pyo3::prelude::*;
use symrs_statmech::noneq::work;

use super::fractions;
use crate::coerce::{fraction, rational};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex, rational_latex};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<HarmonicAction>()?;
    module.add_class::<HarmonicDrive>()?;
    module.add_class::<GaussianWork>()?;
    module.add_class::<TwoLevelDrive>()?;
    module.add_class::<TwoLevelWork>()
}

/// One sudden translation or Langevin hold of a harmonic trap.
#[pyclass(frozen, module = "symrs.statmech.noneq")]
struct HarmonicAction(work::HarmonicAction);

#[pymethods]
impl HarmonicAction {
    #[staticmethod]
    fn shift(displacement: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(work::HarmonicAction::Shift(rational(displacement)?)))
    }
    #[staticmethod]
    fn relax(retention: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(work::HarmonicAction::Relax(rational(retention)?)))
    }
    fn _repr_latex_(&self) -> String {
        let (name, value) = match &self.0 {
            work::HarmonicAction::Shift(value) => ("Trap displacement", value),
            work::HarmonicAction::Relax(value) => ("Relaxation retention", value),
        };
        inline_math(&format!(r"\text{{{name}}} = {}", rational_latex(value)))
    }

    fn __repr__(&self) -> String {
        match &self.0 {
            work::HarmonicAction::Shift(value) => format!("HarmonicAction.shift({value})"),
            work::HarmonicAction::Relax(value) => format!("HarmonicAction.relax({value})"),
        }
    }
}

/// A fixed-stiffness harmonic trap starting at Gibbs equilibrium.
#[pyclass(frozen, module = "symrs.statmech.noneq")]
struct HarmonicDrive(work::HarmonicDrive);

#[pymethods]
impl HarmonicDrive {
    #[new]
    fn new(
        beta: &Bound<'_, PyAny>,
        stiffness: &Bound<'_, PyAny>,
        actions: Vec<Py<HarmonicAction>>,
    ) -> PyResult<Self> {
        work::HarmonicDrive::new(
            rational(beta)?,
            rational(stiffness)?,
            actions
                .iter()
                .map(|action| action.get().0.clone())
                .collect(),
        )
        .map(Self)
        .map_err(symrs_error)
    }
    #[getter]
    fn forward(&self, py: Python<'_>) -> GaussianWork {
        py.detach(|| GaussianWork(self.0.forward()))
    }
    #[getter]
    fn reverse(&self, py: Python<'_>) -> GaussianWork {
        py.detach(|| GaussianWork(self.0.reverse()))
    }
    #[getter]
    fn free_energy_change(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.free_energy_change())
    }
    fn verify_jarzynski(&self, py: Python<'_>) -> bool {
        py.detach(|| self.0.verify_jarzynski())
    }
    fn verify_crooks(&self, py: Python<'_>) -> bool {
        py.detach(|| self.0.verify_crooks())
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\Delta F = {}",
            rational_latex(&self.0.free_energy_change())
        ))
    }

    fn __repr__(&self) -> &'static str {
        "HarmonicDrive()"
    }
}

/// Gaussian work law, including a point mass when variance is zero.
#[pyclass(frozen, module = "symrs.statmech.noneq")]
struct GaussianWork(work::GaussianWork);

#[pymethods]
impl GaussianWork {
    #[getter]
    fn mean(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.mean())
    }
    #[getter]
    fn variance(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.variance())
    }
    fn moment_generating_function(&self, t: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        Ok(PyExpr::from_expr(
            self.0.moment_generating_function(&rational(t)?),
        ))
    }
    fn density_at(&self, work: &Bound<'_, PyAny>) -> PyResult<Option<PyExpr>> {
        Ok(self.0.density_at(&rational(work)?).map(PyExpr::from_expr))
    }
    fn mass_at(&self, py: Python<'_>, work: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.mass_at(&rational(work)?))
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\begin{{aligned}}\mathbb{{E}}[W] &={}\\ \operatorname{{Var}}(W) &={}\end{{aligned}}",
            rational_latex(self.0.mean()),
            rational_latex(self.0.variance())
        ))
    }

    fn __repr__(&self) -> String {
        format!(
            "GaussianWork(mean={}, variance={})",
            self.0.mean(),
            self.0.variance()
        )
    }
}

/// Two-level gap quench with a symmetric stochastic flip.
#[pyclass(frozen, module = "symrs.statmech.noneq")]
struct TwoLevelDrive(work::TwoLevelDrive);

#[pymethods]
impl TwoLevelDrive {
    #[new]
    fn new(
        beta: &Bound<'_, PyAny>,
        initial_gap: &Bound<'_, PyAny>,
        final_gap: &Bound<'_, PyAny>,
        flip: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        work::TwoLevelDrive::new(
            rational(beta)?,
            rational(initial_gap)?,
            rational(final_gap)?,
            rational(flip)?,
        )
        .map(Self)
        .map_err(symrs_error)
    }
    #[getter]
    fn forward(&self) -> TwoLevelWork {
        TwoLevelWork(self.0.forward())
    }
    #[getter]
    fn reverse(&self) -> TwoLevelWork {
        TwoLevelWork(self.0.reverse())
    }
    #[getter]
    fn partition_ratio(&self) -> PyExpr {
        PyExpr::from_expr(self.0.partition_ratio())
    }
    #[getter]
    fn free_energy_change(&self) -> PyExpr {
        PyExpr::from_expr(self.0.free_energy_change())
    }
    fn verify_jarzynski(&self) -> bool {
        self.0.verify_jarzynski()
    }
    fn verify_crooks(&self) -> bool {
        self.0.verify_crooks()
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\begin{{aligned}}\Delta F &={}\\ Z_{{\mathrm{{f}}}}/Z_{{\mathrm{{i}}}} &={}\end{{aligned}}",
            latex(&self.0.free_energy_change()),
            latex(&self.0.partition_ratio())
        ))
    }

    fn __repr__(&self) -> &'static str {
        "TwoLevelDrive()"
    }
}

#[pyclass(frozen, module = "symrs.statmech.noneq")]
struct TwoLevelWork(work::TwoLevelWork);

#[pymethods]
impl TwoLevelWork {
    #[getter]
    fn support(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.support())
    }
    fn probability(&self, work: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        Ok(PyExpr::from_expr(self.0.probability(&rational(work)?)))
    }
    fn moment_generating_function(&self, t: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        Ok(PyExpr::from_expr(
            self.0.moment_generating_function(&rational(t)?),
        ))
    }
    #[getter]
    fn mean(&self) -> PyExpr {
        PyExpr::from_expr(self.0.mean())
    }
    #[getter]
    fn variance(&self) -> PyExpr {
        PyExpr::from_expr(self.0.variance())
    }
    fn _repr_latex_(&self) -> String {
        inline_math(&format!(
            r"\begin{{aligned}}\mathbb{{E}}[W] &={}\\ \operatorname{{Var}}(W) &={}\end{{aligned}}",
            latex(&self.0.mean()),
            latex(&self.0.variance())
        ))
    }

    fn __repr__(&self) -> String {
        format!("TwoLevelWork(support_size={})", self.0.support().len())
    }
}
