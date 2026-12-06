//! Exact diffusion, neutral coalescent moments, demography, and linkage.

use std::num::NonZeroU32;

use pyo3::prelude::*;
use symrs::Expr;
use symrs_bio::popgen as native;

use crate::algebra::matrix::PyMatrix;
use crate::coerce::{Scalar, Variable, wrap_exprs};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex};
use crate::display::html;
use crate::math::{sde::SdeSystem, stats::PiecewiseValue};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<FrequencyDrift>()?;
    module.add_class::<FrequencyDiffusion>()?;
    module.add_class::<NeutralSpectrum>()?;
    module.add_class::<NeutralityConstants>()?;
    module.add_class::<KingmanMoments>()?;
    module.add_class::<Epoch>()?;
    module.add_class::<PiecewiseDemography>()?;
    module.add_class::<ExponentialDemography>()?;
    module.add_class::<OhtaKimuraMoments>()?;
    module.add_function(wrap_pyfunction!(kingman_moments, module)?)
}

/// Constant coefficients of the frequency drift.
#[pyclass(frozen, module = "symrs.bio.popgen")]
struct FrequencyDrift(native::FrequencyDrift);

#[pymethods]
impl FrequencyDrift {
    #[new]
    fn new(py: Python<'_>, genic: Scalar, gain: Scalar, loss: Scalar) -> PyResult<Self> {
        py.detach(|| native::FrequencyDrift::new(&genic.0, &gain.0, &loss.0))
            .map(Self)
            .map_err(symrs_error)
    }

    /// No directional drift or recurrent mutation.
    #[staticmethod]
    fn neutral() -> Self {
        Self(native::FrequencyDrift::neutral())
    }
}

/// A diffusion clock with instantaneous variance c*x*(1-x).
#[pyclass(frozen, module = "symrs.bio.popgen")]
struct FrequencyDiffusion(native::FrequencyDiffusion);

#[pymethods]
impl FrequencyDiffusion {
    #[staticmethod]
    fn wright_fisher(py: Python<'_>, gene_copies: Scalar) -> PyResult<Self> {
        py.detach(|| native::FrequencyDiffusion::wright_fisher(&gene_copies.0))
            .map(Self)
            .map_err(symrs_error)
    }

    #[staticmethod]
    fn moran(py: Python<'_>, gene_copies: Scalar) -> PyResult<Self> {
        py.detach(|| native::FrequencyDiffusion::moran(&gene_copies.0))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Clock multiplier c in the instantaneous quadratic variation.
    #[getter]
    fn variance_rate(&self) -> PyExpr {
        PyExpr::from_expr(self.0.variance_rate().clone())
    }

    /// The Itô SDE without imposed boundary conditions.
    fn sde(
        &self,
        py: Python<'_>,
        state: Variable,
        time: Variable,
        drift: &FrequencyDrift,
    ) -> PyResult<SdeSystem> {
        py.detach(|| self.0.sde(state.0, time.0, &drift.0))
            .map(SdeSystem::from_native)
            .map_err(symrs_error)
    }

    /// Probability of reaching 1 before 0, without recurrent mutation.
    fn fixation_probability(&self, py: Python<'_>, x: Scalar, genic: Scalar) -> PyResult<PyExpr> {
        expression_result(py.detach(|| self.0.fixation_probability(&x.0, &genic.0)))
    }

    /// Mean time to reach either absorbing endpoint.
    fn mean_absorption_time(&self, py: Python<'_>, x: Scalar, genic: Scalar) -> PyResult<PyExpr> {
        expression_result(py.detach(|| self.0.mean_absorption_time(&x.0, &genic.0)))
    }

    /// Mean absorption time conditional on reaching 1.
    fn conditional_time_to_fixation(
        &self,
        py: Python<'_>,
        x: Scalar,
        genic: Scalar,
    ) -> PyResult<PyExpr> {
        expression_result(py.detach(|| self.0.conditional_time_to_fixation(&x.0, &genic.0)))
    }

    /// Mean absorption time conditional on reaching 0.
    fn conditional_time_to_loss(
        &self,
        py: Python<'_>,
        x: Scalar,
        genic: Scalar,
    ) -> PyResult<PyExpr> {
        expression_result(py.detach(|| self.0.conditional_time_to_loss(&x.0, &genic.0)))
    }

    fn neutral_time_to_fixation(&self, py: Python<'_>, x: Scalar) -> PyResult<PyExpr> {
        expression_result(py.detach(|| self.0.neutral_time_to_fixation(&x.0)))
    }

    fn neutral_time_to_loss(&self, py: Python<'_>, x: Scalar) -> PyResult<PyExpr> {
        expression_result(py.detach(|| self.0.neutral_time_to_loss(&x.0)))
    }

    /// Normalized zero-flux density on (0, 1) with positive gain and loss.
    fn stationary_density(
        &self,
        py: Python<'_>,
        x: Scalar,
        drift: &FrequencyDrift,
    ) -> PyResult<PyExpr> {
        expression_result(py.detach(|| self.0.stationary_density(&x.0, &drift.0)))
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "FrequencyDiffusion",
            "Allele-frequency diffusion clock",
            &[
                (
                    "Variance multiplier (c)",
                    inline_math(&latex(self.0.variance_rate())),
                ),
                ("Instantaneous variance", inline_math(r"c\,x(1-x)")),
            ],
        )
    }
}

/// Unfolded neutral frequency spectrum for at least two sampled leaves.
#[pyclass(frozen, module = "symrs.bio.popgen")]
struct NeutralSpectrum(native::NeutralSpectrum);

#[pymethods]
impl NeutralSpectrum {
    #[new]
    fn new(sample: u32) -> PyResult<Self> {
        native::NeutralSpectrum::new(sample)
            .map(Self)
            .map_err(symrs_error)
    }

    /// Expected counts in increasing segregating frequency-class order.
    fn expected_counts(&self, py: Python<'_>, theta: Scalar) -> PyResult<Vec<PyExpr>> {
        py.detach(|| self.0.expected_counts(&theta.0).map(wrap_exprs))
            .map_err(symrs_error)
    }

    /// Weights of the raw Fay–Wu H contrast in frequency-class order.
    fn fay_wu_h_weights(&self, py: Python<'_>) -> Vec<PyExpr> {
        py.detach(|| wrap_exprs(self.0.fay_wu_h_weights()))
    }

    fn neutrality_constants(&self, py: Python<'_>) -> NeutralityConstants {
        NeutralityConstants(py.detach(|| self.0.neutrality_constants()))
    }

    fn tajima_d(&self, py: Python<'_>, counts: Vec<u32>) -> PyResult<PyExpr> {
        expression_result(py.detach(|| self.0.tajima_d(&counts)))
    }

    fn normalized_fay_wu_h(&self, py: Python<'_>, counts: Vec<u32>) -> PyResult<PyExpr> {
        expression_result(py.detach(|| self.0.normalized_fay_wu_h(&counts)))
    }
}

/// Finite-sample coefficients under the constant-size infinite-sites model.
#[pyclass(frozen, module = "symrs.bio.popgen")]
struct NeutralityConstants(native::NeutralityConstants);

#[pymethods]
impl NeutralityConstants {
    /// Harmonic sums (a1, a2) entering the Watterson estimate.
    #[getter]
    fn watterson(&self) -> (PyExpr, PyExpr) {
        let (a1, a2) = self.0.watterson();
        (PyExpr::from_expr(a1.clone()), PyExpr::from_expr(a2.clone()))
    }

    #[getter]
    fn tajima_pairwise_variance(&self) -> (PyExpr, PyExpr) {
        expression_pair(self.0.tajima_pairwise_variance())
    }

    #[getter]
    fn tajima_contrast_variance(&self) -> (PyExpr, PyExpr) {
        expression_pair(self.0.tajima_contrast_variance())
    }

    #[getter]
    fn tajima_denominator(&self) -> (PyExpr, PyExpr) {
        expression_pair(self.0.tajima_denominator())
    }

    #[getter]
    fn fay_wu_variance(&self) -> (PyExpr, PyExpr) {
        expression_pair(self.0.fay_wu_variance())
    }
}

/// Raw moments of the time to the MRCA and total branch length in Kingman time.
#[pyclass(frozen, module = "symrs.bio.popgen")]
struct KingmanMoments(native::KingmanMoments);

#[pymethods]
impl KingmanMoments {
    /// Moments of the time to the MRCA, beginning at order zero.
    #[getter]
    fn mrca(&self) -> Vec<PyExpr> {
        wrap_exprs(self.0.mrca().iter().cloned())
    }

    /// Moments of total branch length below the MRCA, beginning at order zero.
    #[getter]
    fn total_length(&self) -> Vec<PyExpr> {
        wrap_exprs(self.0.total_length().iter().cloned())
    }

    #[getter]
    fn covariance(&self) -> PyExpr {
        PyExpr::from_expr(self.0.covariance().clone())
    }
}

/// Computes raw coalescent moments through the requested order.
#[pyfunction]
fn kingman_moments(py: Python<'_>, sample: NonZeroU32, order: usize) -> KingmanMoments {
    KingmanMoments(py.detach(|| native::kingman_moments(sample, order)))
}

/// A finite interval of constant gene-copy size.
#[pyclass(frozen, module = "symrs.bio.popgen")]
struct Epoch(native::Epoch);

#[pymethods]
impl Epoch {
    #[new]
    fn new(py: Python<'_>, duration: Scalar, gene_copies: Scalar) -> PyResult<Self> {
        py.detach(|| native::Epoch::new(&duration.0, &gene_copies.0))
            .map(Self)
            .map_err(symrs_error)
    }
}

/// Finite epochs ordered backward from the present, followed by a constant tail.
#[pyclass(frozen, module = "symrs.bio.popgen")]
struct PiecewiseDemography(native::PiecewiseDemography);

#[pymethods]
impl PiecewiseDemography {
    #[new]
    fn new(
        py: Python<'_>,
        epochs: Vec<PyRef<'_, Epoch>>,
        tail_gene_copies: Scalar,
    ) -> PyResult<Self> {
        let epochs = epochs.into_iter().map(|epoch| epoch.0.clone()).collect();
        py.detach(|| native::PiecewiseDemography::new(epochs, &tail_gene_copies.0))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Returns (right-continuous instantaneous hazard, cumulative hazard from the present).
    fn hazards(
        &self,
        py: Python<'_>,
        lineages: NonZeroU32,
        time: Scalar,
    ) -> PyResult<(PiecewiseValue, PiecewiseValue)> {
        let (rate, accumulated) = py
            .detach(|| self.0.hazards(lineages, &time.0))
            .map_err(symrs_error)?;
        Ok((rate.into(), accumulated.into()))
    }
}

/// Exponential gene-copy size with a signed growth coefficient in backward time.
#[pyclass(frozen, module = "symrs.bio.popgen")]
struct ExponentialDemography(native::ExponentialDemography);

#[pymethods]
impl ExponentialDemography {
    #[new]
    fn new(py: Python<'_>, present_gene_copies: Scalar, backward_growth: Scalar) -> PyResult<Self> {
        py.detach(|| native::ExponentialDemography::new(&present_gene_copies.0, &backward_growth.0))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Returns (instantaneous hazard, cumulative hazard from the present).
    fn hazards(
        &self,
        py: Python<'_>,
        lineages: NonZeroU32,
        time: Scalar,
    ) -> PyResult<(PyExpr, PyExpr)> {
        let (rate, accumulated) = py
            .detach(|| self.0.hazards(lineages, &time.0))
            .map_err(symrs_error)?;
        Ok((PyExpr::from_expr(rate), PyExpr::from_expr(accumulated)))
    }
}

/// Exact neutral two-locus moments in the given diffusion clock.
///
/// For marginal frequencies p and q, write A = p(1-p), B = q(1-q), and
/// let D be linkage disequilibrium. The shared moment order is
/// (A, B, AB, (1-2p)(1-2q)D, D²).
#[pyclass(frozen, module = "symrs.bio.popgen")]
struct OhtaKimuraMoments(native::OhtaKimuraMoments);

#[pymethods]
impl OhtaKimuraMoments {
    #[new]
    fn new(
        py: Python<'_>,
        clock: &FrequencyDiffusion,
        recombination: Scalar,
        mutation_a: Scalar,
        mutation_b: Scalar,
    ) -> PyResult<Self> {
        py.detach(|| {
            native::OhtaKimuraMoments::new(&clock.0, &recombination.0, &mutation_a.0, &mutation_b.0)
        })
        .map(Self)
        .map_err(symrs_error)
    }

    /// Returns (M, b) for the closed affine moment equation.
    fn system(&self, py: Python<'_>) -> PyResult<(PyMatrix, LinkageVector)> {
        let (matrix, forcing) = py.detach(|| self.0.system()).map_err(symrs_error)?;
        Ok((matrix.into(), linkage_vector(forcing)))
    }

    /// Stationary expectations in the same order as the affine system.
    fn equilibrium(&self, py: Python<'_>) -> PyResult<LinkageVector> {
        py.detach(|| self.0.equilibrium())
            .map(linkage_vector)
            .map_err(symrs_error)
    }

    /// The stationary ratio E[D²]/E[AB], defined for positive two-locus mutation.
    fn stationary_ld_ratio(&self, py: Python<'_>) -> PyResult<PyExpr> {
        expression_result(py.detach(|| self.0.stationary_ld_ratio()))
    }
}

fn expression_result(result: Result<Expr, native::PopulationError>) -> PyResult<PyExpr> {
    result.map(PyExpr::from_expr).map_err(symrs_error)
}

fn expression_pair([first, second]: &[Expr; 2]) -> (PyExpr, PyExpr) {
    (
        PyExpr::from_expr(first.clone()),
        PyExpr::from_expr(second.clone()),
    )
}

type LinkageVector = (PyExpr, PyExpr, PyExpr, PyExpr, PyExpr);

fn linkage_vector(values: [Expr; 5]) -> LinkageVector {
    let [a, b, joint, mixed, square] = values.map(PyExpr::from_expr);
    (a, b, joint, mixed, square)
}
