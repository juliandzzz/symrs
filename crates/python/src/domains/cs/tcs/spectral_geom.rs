//! Exact primal and dual certificates for weighted hypergraph tensors.

use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use pyo3::Borrowed;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyMapping, PyTuple};

use symrs_algebra::high_precision::BinaryPrecision;
use symrs_tcs::spectral_geom::{self as native, AxiomId, Placement, SpectralGeomLimits};
use symrs_verify::smt::SmtBackend;

use super::super::verify::{ProofCertificate, relation_operator};
use super::{read_polynomial, tcs_error, write_polynomial};
use crate::algebra::poly::PyPolynomial;
use crate::coerce::{expr, fraction, rational};
use crate::core::{
    PyExpr,
    latex::{inline_math, rational_latex},
};
use crate::display::{html, svg};
use crate::numerics::PyRealBall;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PySpectralGeomLimits>()?;
    module.add_class::<PyAxiomProfile>()?;
    module.add_class::<PyWeightedHypergraphTensor>()?;
    module.add_class::<PyLinearSpectralExpr>()?;
    module.add_class::<PyPrimalLowerBoundCertificate>()?;
    module.add_class::<PyDualLpCertificate>()?;
    module.add_class::<PyLpExtremalWitness>()?;
    module.add_class::<PyNonlinearMetricCertificate>()?;
    module.add_class::<PyMetricCounterexample>()?;
    module.add_class::<PyLinearProofOutcome>()?;
    module.add_class::<PyMetricProofOutcome>()?;
    module.add_class::<PyCegarOutcome>()?;
    module.add_function(wrap_pyfunction!(intrinsic_volume_1d, module)?)?;
    module.add_function(wrap_pyfunction!(intrinsic_volume_2d, module)?)?;
    module.add_function(wrap_pyfunction!(intrinsic_volume_3d, module)?)?;
    module.add_function(wrap_pyfunction!(optimize_1d_exact, module)?)?;
    module.add_function(wrap_pyfunction!(certify_euclidean_placement, module)?)?;
    module.add_function(wrap_pyfunction!(search_euclidean_lower_bound, module)?)?;
    module.add_function(wrap_pyfunction!(evaluate_calibrated_tripod, module)?)?;
    module.add_function(wrap_pyfunction!(evaluate_calibrated_star_tree, module)?)?;
    module.add_function(wrap_pyfunction!(
        evaluate_calibrated_star_tree_with_subset_costs,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(prove_linear_bound_lp, module)?)?;
    module.add_function(wrap_pyfunction!(
        prove_quadratic_cat0_inequality_sos,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(prove_metric_inequality_smt, module)?)?;
    module.add_function(wrap_pyfunction!(prove_linear_or_separate_cegar, module)?)?;
    module.add_function(wrap_pyfunction!(rectangular_mm_exponent, module)?)?;
    Ok(())
}

/// Finite budgets for spectral bounds, nonlinear solvers, and placement search.
#[pyclass(
    name = "SpectralGeomLimits",
    module = "symrs.tcs.spectral_geom",
    frozen
)]
struct PySpectralGeomLimits(native::SpectralGeomLimits);

#[pymethods]
impl PySpectralGeomLimits {
    #[new]
    #[pyo3(signature = (*, max_sites=None, max_lp_pivots=None, max_smt_theory_checks=None, ball_precision_bits=None, max_search_restarts=None, max_search_iterations=None, max_rounding_denominator=None))]
    fn new(
        max_sites: Option<usize>,
        max_lp_pivots: Option<usize>,
        max_smt_theory_checks: Option<usize>,
        ball_precision_bits: Option<u32>,
        max_search_restarts: Option<usize>,
        max_search_iterations: Option<usize>,
        max_rounding_denominator: Option<u64>,
    ) -> Self {
        let defaults = SpectralGeomLimits::default();
        Self(SpectralGeomLimits {
            max_sites: max_sites.unwrap_or(defaults.max_sites),
            max_lp_pivots: max_lp_pivots.unwrap_or(defaults.max_lp_pivots),
            max_smt_theory_checks: max_smt_theory_checks.unwrap_or(defaults.max_smt_theory_checks),
            ball_precision_bits: ball_precision_bits.unwrap_or(defaults.ball_precision_bits),
            max_search_restarts: max_search_restarts.unwrap_or(defaults.max_search_restarts),
            max_search_iterations: max_search_iterations.unwrap_or(defaults.max_search_iterations),
            max_rounding_denominator: max_rounding_denominator
                .unwrap_or(defaults.max_rounding_denominator),
        })
    }

    #[getter]
    fn max_sites(&self) -> usize {
        self.0.max_sites
    }

    #[getter]
    fn max_lp_pivots(&self) -> usize {
        self.0.max_lp_pivots
    }

    #[getter]
    fn max_smt_theory_checks(&self) -> usize {
        self.0.max_smt_theory_checks
    }

    #[getter]
    fn ball_precision_bits(&self) -> u32 {
        self.0.ball_precision_bits
    }

    #[getter]
    fn max_search_restarts(&self) -> usize {
        self.0.max_search_restarts
    }

    #[getter]
    fn max_search_iterations(&self) -> usize {
        self.0.max_search_iterations
    }

    #[getter]
    fn max_rounding_denominator(&self) -> u64 {
        self.0.max_rounding_denominator
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "SpectralGeomLimits",
            "Resource budgets",
            &[
                ("max_sites", self.0.max_sites.to_string()),
                ("max_lp_pivots", self.0.max_lp_pivots.to_string()),
                (
                    "max_smt_theory_checks",
                    self.0.max_smt_theory_checks.to_string(),
                ),
                (
                    "ball_precision_bits",
                    self.0.ball_precision_bits.to_string(),
                ),
                (
                    "max_search_restarts",
                    self.0.max_search_restarts.to_string(),
                ),
                (
                    "max_search_iterations",
                    self.0.max_search_iterations.to_string(),
                ),
                (
                    "max_rounding_denominator",
                    self.0.max_rounding_denominator.to_string(),
                ),
            ],
        )
    }
}

/// An immutable collection of named spectral-geometry premises.
#[pyclass(name = "AxiomProfile", module = "symrs.tcs.spectral_geom", frozen)]
struct PyAxiomProfile(native::AxiomProfile);

#[pymethods]
impl PyAxiomProfile {
    #[staticmethod]
    fn custom(name: &str, axioms: Vec<String>) -> PyResult<Self> {
        let axioms = axioms
            .iter()
            .map(|tag| axiom_id(tag))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(Self(native::AxiomProfile::custom(name, axioms)))
    }

    #[staticmethod]
    fn base_spectral() -> Self {
        Self(native::AxiomProfile::base_spectral())
    }

    #[staticmethod]
    fn euclidean_triangle() -> Self {
        Self(native::AxiomProfile::euclidean_triangle())
    }

    #[staticmethod]
    fn cat0_metric() -> Self {
        Self(native::AxiomProfile::cat0_metric())
    }

    #[staticmethod]
    fn calibrated_tripod() -> Self {
        Self(native::AxiomProfile::calibrated_tripod())
    }

    #[staticmethod]
    fn euclidean_chart(dimension: usize) -> PyResult<Self> {
        native::AxiomProfile::euclidean_chart(dimension)
            .map(Self)
            .map_err(tcs_error)
    }

    fn with_name(&self, name: &str) -> Self {
        Self(self.0.clone().with_name(name))
    }

    fn with_axiom(&self, tag: &str) -> PyResult<Self> {
        Ok(Self(self.0.clone().with_axiom(axiom_id(tag)?)))
    }

    fn without_axiom(&self, tag: &str) -> PyResult<Self> {
        Ok(Self(self.0.clone().without_axiom(axiom_id(tag)?)))
    }

    fn contains(&self, tag: &str) -> PyResult<bool> {
        Ok(self.0.contains(axiom_id(tag)?))
    }

    #[getter]
    fn name(&self) -> &str {
        self.0.name()
    }

    #[getter]
    fn tags(&self) -> Vec<String> {
        self.0.tags()
    }

    #[getter]
    fn has_nonlinear_axioms(&self) -> bool {
        self.0.has_nonlinear_axioms()
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "AxiomProfile",
            self.0.name(),
            &[("Axioms", self.0.tags().join(", "))],
        )
    }
}

/// A tensor product of pair wires and higher-order diagonal tensors.
#[pyclass(
    name = "WeightedHypergraphTensor",
    module = "symrs.tcs.spectral_geom",
    frozen
)]
struct PyWeightedHypergraphTensor(native::WeightedHypergraphTensor);

#[pymethods]
impl PyWeightedHypergraphTensor {
    #[new]
    fn new(
        py: Python<'_>,
        site_count: usize,
        weighted_subsets: Vec<WeightedSubset>,
    ) -> PyResult<Self> {
        py.detach(|| {
            native::WeightedHypergraphTensor::new(site_count, subset_terms(weighted_subsets))
        })
        .map(Self)
        .map_err(tcs_error)
    }

    #[staticmethod]
    fn from_graph_edges(
        py: Python<'_>,
        site_count: usize,
        edges: Vec<(usize, usize, Rational)>,
    ) -> PyResult<Self> {
        py.detach(|| {
            native::WeightedHypergraphTensor::from_graph_edges(
                site_count,
                edges.into_iter().map(|(i, j, w)| (i, j, w.0)),
            )
        })
        .map(Self)
        .map_err(tcs_error)
    }

    #[staticmethod]
    fn matrix_multiplication(
        py: Python<'_>,
        a: Rational,
        b: Rational,
        c: Rational,
    ) -> PyResult<Self> {
        py.detach(|| native::WeightedHypergraphTensor::matrix_multiplication(a.0, b.0, c.0))
            .map(Self)
            .map_err(tcs_error)
    }

    #[staticmethod]
    fn triangle() -> Self {
        Self(native::WeightedHypergraphTensor::triangle())
    }

    #[staticmethod]
    fn cycle(py: Python<'_>, k: usize) -> PyResult<Self> {
        check_site_cap(k)?;
        py.detach(|| native::WeightedHypergraphTensor::cycle(k))
            .map(Self)
            .map_err(tcs_error)
    }

    #[staticmethod]
    fn complete_graph(py: Python<'_>, k: usize) -> PyResult<Self> {
        check_site_cap(k)?;
        py.detach(|| native::WeightedHypergraphTensor::complete_graph(k))
            .map(Self)
            .map_err(tcs_error)
    }

    #[staticmethod]
    fn complete_uniform_hypergraph(py: Python<'_>, k: usize, r: usize) -> PyResult<Self> {
        py.detach(|| native::WeightedHypergraphTensor::complete_uniform_hypergraph(k, r))
            .map(Self)
            .map_err(tcs_error)
    }

    fn tensor_product(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.tensor_product(&other.0))
            .map(Self)
            .map_err(tcs_error)
    }

    fn to_linear_expr(&self, py: Python<'_>) -> PyLinearSpectralExpr {
        py.detach(|| PyLinearSpectralExpr(self.0.to_linear_expr()))
    }

    fn additive_sum_upper_bound(
        &self,
        py: Python<'_>,
        max_branch_cost: &Bound<'_, PyAny>,
        shared_sites: Vec<usize>,
        branch_count: usize,
    ) -> PyResult<PyExpr> {
        let max_branch_cost = expr(max_branch_cost)?;
        py.detach(|| {
            self.0
                .additive_sum_upper_bound(&max_branch_cost, &shared_sites, branch_count)
        })
        .map(PyExpr::from_expr)
        .map_err(tcs_error)
    }

    #[getter]
    fn site_count(&self) -> usize {
        self.0.site_count()
    }

    #[getter]
    fn weights<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        fraction_map(py, self.0.weights())
    }

    fn _repr_latex_(&self) -> String {
        let factors = self
            .0
            .weights()
            .iter()
            .map(|(&mask, weight)| {
                let sites = subset_indices(mask);
                let symbol = if mask.count_ones() == 2 {
                    "E"
                } else {
                    r"\Delta"
                };
                format!(r"{symbol}_{{{sites}}}(2)^{{{}}}", rational_latex(weight))
            })
            .collect::<Vec<_>>();
        let product = if factors.is_empty() {
            "1".to_owned()
        } else {
            factors.join(r" \otimes ")
        };
        inline_math(&product)
    }

    fn _repr_svg_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            tensor_diagram(
                &self.0,
                site_labels(self.0.site_count()),
                "Weighted hypergraph tensor",
            )
        })
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "WeightedHypergraphTensor",
            "Pair wires and shared hyperedges",
            &[
                ("Sites", self.0.site_count().to_string()),
                ("Weighted subsets", self.0.weights().len().to_string()),
                (
                    "Spectral form",
                    self.0.to_linear_expr().to_expr().to_string(),
                ),
            ],
        )
    }
}

/// An exact affine form in pair and higher-order subset variables.
#[pyclass(
    name = "LinearSpectralExpr",
    module = "symrs.tcs.spectral_geom",
    frozen
)]
struct PyLinearSpectralExpr(native::LinearSpectralExpr);

#[pymethods]
impl PyLinearSpectralExpr {
    #[new]
    #[pyo3(signature = (site_count, terms, constant=None))]
    fn new(
        py: Python<'_>,
        site_count: usize,
        terms: Vec<WeightedSubset>,
        constant: Option<Rational>,
    ) -> PyResult<Self> {
        let constant = constant.map_or_else(BigRational::zero, |c| c.0);
        py.detach(|| native::LinearSpectralExpr::new(site_count, subset_terms(terms), constant))
            .map(Self)
            .map_err(tcs_error)
    }

    fn to_expr(&self, py: Python<'_>) -> PyExpr {
        py.detach(|| PyExpr::from_expr(self.0.to_expr()))
    }

    fn _repr_latex_(&self) -> String {
        spectral_form_latex(&self.0)
    }

    #[getter]
    fn site_count(&self) -> usize {
        self.0.site_count()
    }

    #[getter]
    fn constant(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.constant())
    }

    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        fraction_map(py, self.0.coefficients())
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "LinearSpectralExpr",
            "Affine spectral form",
            &[
                ("Sites", self.0.site_count().to_string()),
                ("Expression", self.0.to_expr().to_string()),
            ],
        )
    }
}

/// Replayable exact placement and interval enclosure for a spectral lower bound.
#[pyclass(
    name = "PrimalLowerBoundCertificate",
    module = "symrs.tcs.spectral_geom",
    frozen
)]
struct PyPrimalLowerBoundCertificate(native::PrimalLowerBoundCertificate);

#[pymethods]
impl PyPrimalLowerBoundCertificate {
    #[getter]
    fn tensor(&self) -> PyWeightedHypergraphTensor {
        PyWeightedHypergraphTensor(self.0.tensor.clone())
    }

    #[getter]
    fn axiom_profile(&self) -> PyAxiomProfile {
        PyAxiomProfile(self.0.axiom_profile.clone())
    }

    #[getter]
    fn placement_kind(&self) -> &'static str {
        match self.0.placement {
            Placement::Euclidean { .. } => "euclidean",
            Placement::CalibratedMetric { .. } => "calibrated_metric",
        }
    }

    #[getter]
    fn dimension(&self) -> Option<usize> {
        match self.0.placement {
            Placement::Euclidean { dimension, .. } => Some(dimension),
            Placement::CalibratedMetric { .. } => None,
        }
    }

    #[getter]
    fn coordinates(&self, py: Python<'_>) -> PyResult<Option<Vec<Vec<Py<PyAny>>>>> {
        match &self.0.placement {
            Placement::Euclidean { coordinates, .. } => coordinates
                .iter()
                .map(|point| {
                    point
                        .iter()
                        .map(|coordinate| fraction(py, coordinate))
                        .collect()
                })
                .collect::<PyResult<_>>()
                .map(Some),
            Placement::CalibratedMetric { .. } => Ok(None),
        }
    }

    #[getter]
    fn placement_label(&self) -> Option<&str> {
        match &self.0.placement {
            Placement::Euclidean { .. } => None,
            Placement::CalibratedMetric { label, .. } => Some(label),
        }
    }

    #[getter]
    fn distances<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        match &self.0.placement {
            Placement::Euclidean { .. } => Ok(None),
            Placement::CalibratedMetric { distances, .. } => fraction_map(py, distances).map(Some),
        }
    }

    #[getter]
    fn subset_costs<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        match &self.0.placement {
            Placement::Euclidean { .. } => Ok(None),
            Placement::CalibratedMetric { subset_costs, .. } => {
                fraction_map(py, subset_costs).map(Some)
            }
        }
    }

    #[getter]
    fn subset_values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        subset_map(py, &self.0.subset_values, |_, value| {
            Ok(PyRealBall::from(value.clone()))
        })
    }

    #[getter]
    fn exact_subset_exprs<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.0
            .exact_subset_exprs
            .as_ref()
            .map(|values| subset_map(py, values, |_, value| Ok(PyExpr::from_expr(value.clone()))))
            .transpose()
    }

    #[getter]
    fn numerator_ball(&self) -> PyRealBall {
        self.0.numerator_ball.clone().into()
    }

    #[getter]
    fn denominator_ball(&self) -> PyRealBall {
        self.0.denominator_ball.clone().into()
    }

    #[getter]
    fn ratio_ball(&self) -> PyRealBall {
        self.0.ratio_ball.clone().into()
    }

    #[getter]
    fn exact_ratio(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        self.0
            .exact_ratio
            .as_ref()
            .map(|value| fraction(py, value))
            .transpose()
    }

    fn certified_lower_bound(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.certified_lower_bound())
    }

    fn certified_upper_bound(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.certified_upper_bound())
    }

    #[pyo3(signature = (*, limits=None))]
    fn verify(&self, py: Python<'_>, limits: Option<&PySpectralGeomLimits>) -> PyResult<bool> {
        py.detach(|| self.0.verify(limits_or_default(limits)))
            .map(|()| true)
            .map_err(tcs_error)
    }

    fn to_json(&self, py: Python<'_>) -> String {
        py.detach(|| self.0.to_json())
    }

    #[pyo3(signature = (theorem_name="spectral_lower_bound"))]
    fn export_lean4(&self, py: Python<'_>, theorem_name: &str) -> PyResult<String> {
        py.detach(|| self.0.export_lean4(theorem_name))
            .map_err(tcs_error)
    }

    fn _repr_svg_(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| placement_diagram(&self.0)).map_err(tcs_error)
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "PrimalLowerBoundCertificate",
            self.0.axiom_profile.name(),
            &[
                (
                    "Placement",
                    match &self.0.placement {
                        Placement::Euclidean { dimension, .. } => {
                            format!("Euclidean ({dimension}D)")
                        }
                        Placement::CalibratedMetric { label, .. } => label.clone(),
                    },
                ),
                ("Sites", self.0.tensor.site_count().to_string()),
                (
                    "Certified ratio",
                    format!(
                        "[{}, {}]",
                        self.0.ratio_ball.lower(),
                        self.0.ratio_ball.upper()
                    ),
                ),
            ],
        )
    }
}

/// An exact Farkas proof of a spectral upper bound under the stated premises.
#[pyclass(name = "DualLpCertificate", module = "symrs.tcs.spectral_geom", frozen)]
struct PyDualLpCertificate(native::DualLpCertificate);

#[pymethods]
impl PyDualLpCertificate {
    #[getter]
    fn site_count(&self) -> usize {
        self.0.site_count
    }

    #[getter]
    fn axiom_profile(&self) -> PyAxiomProfile {
        PyAxiomProfile(self.0.axiom_profile.clone())
    }

    #[getter]
    fn target(&self) -> PyLinearSpectralExpr {
        PyLinearSpectralExpr(self.0.target.clone())
    }

    #[getter]
    fn claimed_upper_bound(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.claimed_upper_bound)
    }

    #[getter]
    fn tight_lp_bound(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.tight_lp_bound)
    }

    #[getter]
    fn slack_weights<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        fraction_map(py, &self.0.slack_weights)
    }

    #[getter]
    fn multipliers(&self, py: Python<'_>) -> PyResult<Vec<(LinearConstraintView, Py<PyAny>)>> {
        self.0
            .multipliers
            .iter()
            .map(|(row, weight)| Ok((linear_constraint_view(py, row)?, fraction(py, weight)?)))
            .collect()
    }

    #[getter]
    fn extra_constraints(&self, py: Python<'_>) -> PyResult<Vec<LinearConstraintView>> {
        self.0
            .extra_constraints()
            .iter()
            .map(|row| linear_constraint_view(py, row))
            .collect()
    }

    fn verify(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| self.0.verify())
            .map(|()| true)
            .map_err(tcs_error)
    }

    fn to_json(&self, py: Python<'_>) -> String {
        py.detach(|| native::dual_lp_to_json(&self.0))
    }

    #[pyo3(signature = (theorem_name="spectral_upper_bound"))]
    fn export_lean4(&self, py: Python<'_>, theorem_name: &str) -> PyResult<String> {
        py.detach(|| native::dual_lp_to_lean4(&self.0, theorem_name))
            .map_err(tcs_error)
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "DualLpCertificate",
            "Exact rational Farkas identity",
            &[
                ("Profile", self.0.axiom_profile.name().to_owned()),
                (
                    "Claimed upper bound",
                    self.0.claimed_upper_bound.to_string(),
                ),
                ("Tight LP bound", self.0.tight_lp_bound.to_string()),
                (
                    "Nonzero premise multipliers",
                    self.0.multipliers.len().to_string(),
                ),
            ],
        )
    }
}

/// An exact optimal point of the linear relaxation, not necessarily a metric.
#[pyclass(name = "LpExtremalWitness", module = "symrs.tcs.spectral_geom", frozen)]
struct PyLpExtremalWitness(native::LpExtremalWitness);

#[pymethods]
impl PyLpExtremalWitness {
    #[getter]
    fn objective_value(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.objective_value)
    }

    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        fraction_map(py, &self.0.values)
    }

    #[getter]
    fn violated_nonlinear_axioms(&self, py: Python<'_>) -> PyResult<Vec<ViolationView>> {
        self.0
            .violated_nonlinear_axioms
            .iter()
            .map(|violation| {
                Ok((
                    violation.axiom.tag(),
                    violation.label.clone(),
                    fraction(py, &violation.deficit)?,
                ))
            })
            .collect()
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "LpExtremalWitness",
            "Extremum of the linear relaxation",
            &[
                ("Objective value", self.0.objective_value.to_string()),
                ("Subset values", self.0.values.len().to_string()),
                (
                    "Nonlinear violations",
                    self.0.violated_nonlinear_axioms.len().to_string(),
                ),
            ],
        )
    }
}

/// A solved metric inequality with its recorded profile and proof method.
#[pyclass(
    name = "NonlinearMetricCertificate",
    module = "symrs.tcs.spectral_geom",
    frozen
)]
struct PyNonlinearMetricCertificate(native::NonlinearMetricCertificate);

#[pymethods]
impl PyNonlinearMetricCertificate {
    #[getter]
    fn site_count(&self) -> usize {
        self.0.site_count
    }

    #[getter]
    fn axiom_profile(&self) -> PyAxiomProfile {
        PyAxiomProfile(self.0.axiom_profile.clone())
    }

    #[getter]
    fn normalize_edge(&self) -> Option<(usize, usize)> {
        self.0.normalize_edge
    }

    #[getter]
    fn target_nonnegative(&self) -> PyResult<PyPolynomial> {
        write_polynomial(self.0.target_nonnegative.clone())
    }

    #[getter]
    fn used_axioms(&self) -> Vec<(String, String)> {
        self.0
            .used_axioms
            .iter()
            .map(|(axiom, label)| (axiom.tag(), label.clone()))
            .collect()
    }

    #[getter]
    fn method(&self) -> &'static str {
        match self.0.method {
            native::NonlinearProofMethod::SmtNra(_) => "smt_nra",
            native::NonlinearProofMethod::QuadraticLpSos(_) => "quadratic_lp_sos",
            native::NonlinearProofMethod::PositivstellensatzSos(_) => "positivstellensatz_sos",
        }
    }

    #[getter]
    fn backend(&self) -> Option<&'static str> {
        match self.0.method {
            native::NonlinearProofMethod::SmtNra(SmtBackend::Cad) => Some("cad"),
            native::NonlinearProofMethod::SmtNra(SmtBackend::Nlsat) => Some("nlsat"),
            _ => None,
        }
    }

    #[getter]
    fn extra_constraints(&self) -> PyResult<Vec<(String, PyPolynomial, String)>> {
        self.0
            .extra_constraints
            .iter()
            .map(|(label, lhs, op)| {
                Ok((
                    label.clone(),
                    write_polynomial(lhs.clone())?,
                    op.to_string(),
                ))
            })
            .collect()
    }

    /// Return the self-contained proof, or None for a solver replay certificate.
    fn to_proof_certificate(&self, py: Python<'_>) -> Option<ProofCertificate> {
        py.detach(|| match &self.0.method {
            native::NonlinearProofMethod::PositivstellensatzSos(proof) => {
                Some((**proof).clone().into())
            }
            _ => None,
        })
    }

    fn verify(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| self.0.verify())
            .map(|()| true)
            .map_err(tcs_error)
    }

    fn to_json(&self, py: Python<'_>) -> String {
        py.detach(|| native::nonlinear_metric_to_json(&self.0))
    }

    #[pyo3(signature = (theorem_name="metric_inequality"))]
    fn export_lean4(&self, py: Python<'_>, theorem_name: &str) -> PyResult<String> {
        py.detach(|| native::nonlinear_metric_to_lean4(&self.0, theorem_name))
            .map_err(tcs_error)
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "NonlinearMetricCertificate",
            self.method(),
            &[
                ("Profile", self.0.axiom_profile.name().to_owned()),
                ("Sites", self.0.site_count.to_string()),
                (
                    "Target ≥ 0",
                    self.0.target_nonnegative.to_expr().to_string(),
                ),
                ("Premises used", self.0.used_axioms.len().to_string()),
            ],
        )
    }
}

/// An exact counterexample to the nonnegative metric target.
#[pyclass(
    name = "MetricCounterexample",
    module = "symrs.tcs.spectral_geom",
    frozen
)]
struct PyMetricCounterexample(native::MetricCounterexample);

#[pymethods]
impl PyMetricCounterexample {
    #[getter]
    fn target_value(&self) -> &str {
        &self.0.target_value
    }

    #[getter]
    fn distances<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        subset_map(py, &self.0.distances, |_, value| Ok(value.clone()))
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "MetricCounterexample",
            "Exact rational or algebraic distances",
            &[
                ("Negative target value", self.0.target_value.clone()),
                ("Distances", self.0.distances.len().to_string()),
            ],
        )
    }
}

/// A Farkas certificate or an extremal witness for the relaxation.
#[pyclass(
    name = "LinearProofOutcome",
    module = "symrs.tcs.spectral_geom",
    frozen
)]
struct PyLinearProofOutcome(native::LinearProofOutcome);

#[pymethods]
impl PyLinearProofOutcome {
    #[getter]
    fn kind(&self) -> &'static str {
        match self.0 {
            native::LinearProofOutcome::Proved(_) => "proved",
            native::LinearProofOutcome::NotImpliedByLinearRelaxation(_) => {
                "not_implied_by_linear_relaxation"
            }
        }
    }

    #[getter]
    fn certificate(&self) -> Option<PyDualLpCertificate> {
        match &self.0 {
            native::LinearProofOutcome::Proved(value) => {
                Some(PyDualLpCertificate((**value).clone()))
            }
            _ => None,
        }
    }

    #[getter]
    fn witness(&self) -> Option<PyLpExtremalWitness> {
        match &self.0 {
            native::LinearProofOutcome::NotImpliedByLinearRelaxation(value) => {
                Some(PyLpExtremalWitness(value.clone()))
            }
            _ => None,
        }
    }

    fn _repr_html_(&self) -> String {
        let (label, detail) = match &self.0 {
            native::LinearProofOutcome::Proved(certificate) => {
                ("Tight LP bound", certificate.tight_lp_bound.to_string())
            }
            native::LinearProofOutcome::NotImpliedByLinearRelaxation(witness) => {
                ("Relaxation objective", witness.objective_value.to_string())
            }
        };
        html::card("LinearProofOutcome", self.kind(), &[(label, detail)])
    }
}

/// A proved metric inequality, exact counterexample, or inconclusive solver result.
#[pyclass(
    name = "MetricProofOutcome",
    module = "symrs.tcs.spectral_geom",
    frozen
)]
struct PyMetricProofOutcome(native::MetricProofOutcome);

#[pymethods]
impl PyMetricProofOutcome {
    #[getter]
    fn kind(&self) -> &'static str {
        match self.0 {
            native::MetricProofOutcome::Proved(_) => "proved",
            native::MetricProofOutcome::Counterexample(_) => "counterexample",
            native::MetricProofOutcome::Unknown(_) => "unknown",
        }
    }

    #[getter]
    fn certificate(&self) -> Option<PyNonlinearMetricCertificate> {
        match &self.0 {
            native::MetricProofOutcome::Proved(value) => {
                Some(PyNonlinearMetricCertificate(value.clone()))
            }
            _ => None,
        }
    }

    #[getter]
    fn counterexample(&self) -> Option<PyMetricCounterexample> {
        match &self.0 {
            native::MetricProofOutcome::Counterexample(value) => {
                Some(PyMetricCounterexample(value.clone()))
            }
            _ => None,
        }
    }

    #[getter]
    fn reason(&self) -> Option<&str> {
        match &self.0 {
            native::MetricProofOutcome::Unknown(reason) => Some(reason),
            _ => None,
        }
    }

    fn _repr_html_(&self) -> String {
        let (label, detail) = match &self.0 {
            native::MetricProofOutcome::Proved(certificate) => (
                "Nonnegative target",
                certificate.target_nonnegative.to_expr().to_string(),
            ),
            native::MetricProofOutcome::Counterexample(counterexample) => {
                ("Negative target value", counterexample.target_value.clone())
            }
            native::MetricProofOutcome::Unknown(reason) => ("Solver reason", reason.clone()),
        };
        html::card("MetricProofOutcome", self.kind(), &[(label, detail)])
    }
}

/// The outcome of linear proof search and nonlinear separation.
#[pyclass(name = "CegarOutcome", module = "symrs.tcs.spectral_geom", frozen)]
struct PyCegarOutcome(native::CegarOutcome);

#[pymethods]
impl PyCegarOutcome {
    #[getter]
    fn kind(&self) -> &'static str {
        match self.0 {
            native::CegarOutcome::Proved(_) => "proved",
            native::CegarOutcome::Separated { .. } => "separated",
        }
    }

    #[getter]
    fn certificate(&self) -> Option<PyDualLpCertificate> {
        match &self.0 {
            native::CegarOutcome::Proved(value) => Some(PyDualLpCertificate((**value).clone())),
            _ => None,
        }
    }

    #[getter]
    fn witness(&self) -> Option<PyLpExtremalWitness> {
        match &self.0 {
            native::CegarOutcome::Separated { witness: value, .. } => {
                Some(PyLpExtremalWitness(value.clone()))
            }
            _ => None,
        }
    }

    #[getter]
    fn metric_outcome(&self) -> Option<PyMetricProofOutcome> {
        match &self.0 {
            native::CegarOutcome::Separated {
                metric_outcome: Some(value),
                ..
            } => Some(PyMetricProofOutcome((**value).clone())),
            _ => None,
        }
    }

    fn _repr_html_(&self) -> String {
        let (label, detail) = match &self.0 {
            native::CegarOutcome::Proved(certificate) => {
                ("Tight LP bound", certificate.tight_lp_bound.to_string())
            }
            native::CegarOutcome::Separated { witness, .. } => {
                ("Relaxation objective", witness.objective_value.to_string())
            }
        };
        html::card("CegarOutcome", self.kind(), &[(label, detail)])
    }
}

/// Return the exact length of the convex hull of real coordinates.
#[pyfunction]
fn intrinsic_volume_1d(py: Python<'_>, points: Vec<Rational>) -> PyResult<Py<PyAny>> {
    let points = rationals(points);
    fraction(py, &py.detach(|| native::intrinsic_volume_1d(&points)))
}

/// Return half the planar hull perimeter, its exact expression, and hull indices.
#[pyfunction]
#[pyo3(signature = (points, *, precision=128))]
fn intrinsic_volume_2d(
    py: Python<'_>,
    points: Vec<[Rational; 2]>,
    precision: u32,
) -> PyResult<(PyRealBall, PyExpr, Vec<usize>)> {
    let points = points
        .into_iter()
        .map(|[x, y]| (x.0, y.0))
        .collect::<Vec<_>>();
    let precision = BinaryPrecision::new(precision).map_err(symrs_error)?;
    let (ball, exact, hull) = py
        .detach(|| native::intrinsic_volume_2d(&points, precision))
        .map_err(tcs_error)?;
    Ok((ball.into(), PyExpr::from_expr(exact), hull))
}

/// Return the spatial first intrinsic volume with solid facet and edge counts.
#[pyfunction]
#[pyo3(signature = (points, *, precision=128))]
fn intrinsic_volume_3d(
    py: Python<'_>,
    points: Vec<[Rational; 3]>,
    precision: u32,
) -> PyResult<(PyRealBall, usize, usize)> {
    let points = points
        .into_iter()
        .map(|[x, y, z]| (x.0, y.0, z.0))
        .collect::<Vec<_>>();
    let precision = BinaryPrecision::new(precision).map_err(symrs_error)?;
    let (ball, facets, edges) = py
        .detach(|| native::intrinsic_volume_3d(&points, precision))
        .map_err(tcs_error)?;
    Ok((ball.into(), facets, edges))
}

/// Optimize the line placement by exhaustive exact cuts.
#[pyfunction]
#[pyo3(signature = (tensor, *, limits=None))]
fn optimize_1d_exact(
    py: Python<'_>,
    tensor: &PyWeightedHypergraphTensor,
    limits: Option<&PySpectralGeomLimits>,
) -> PyResult<PyPrimalLowerBoundCertificate> {
    let limits = limits_or_default(limits);
    py.detach(|| native::optimize_1d_exact(&tensor.0, limits))
        .map(PyPrimalLowerBoundCertificate)
        .map_err(tcs_error)
}

/// Certify an exact Euclidean placement in dimension 1, 2, or 3.
#[pyfunction]
#[pyo3(signature = (tensor, dimension, coordinates, *, limits=None))]
fn certify_euclidean_placement(
    py: Python<'_>,
    tensor: &PyWeightedHypergraphTensor,
    dimension: usize,
    coordinates: Vec<Vec<Rational>>,
    limits: Option<&PySpectralGeomLimits>,
) -> PyResult<PyPrimalLowerBoundCertificate> {
    let coordinates = coordinates.into_iter().map(rationals).collect();
    let limits = limits_or_default(limits);
    py.detach(|| native::certify_euclidean_placement(&tensor.0, dimension, coordinates, limits))
        .map(PyPrimalLowerBoundCertificate)
        .map_err(tcs_error)
}

/// Search a Euclidean chart and rationally replay the returned placement.
#[pyfunction]
#[pyo3(signature = (tensor, dimension, *, limits=None))]
fn search_euclidean_lower_bound(
    py: Python<'_>,
    tensor: &PyWeightedHypergraphTensor,
    dimension: usize,
    limits: Option<&PySpectralGeomLimits>,
) -> PyResult<PyPrimalLowerBoundCertificate> {
    let limits = limits_or_default(limits);
    py.detach(|| native::search_euclidean_lower_bound(&tensor.0, dimension, limits))
        .map(PyPrimalLowerBoundCertificate)
        .map_err(tcs_error)
}

/// Evaluate the calibrated unit-arm tripod on three leaves.
#[pyfunction]
#[pyo3(signature = (tensor, *, limits=None))]
fn evaluate_calibrated_tripod(
    py: Python<'_>,
    tensor: &PyWeightedHypergraphTensor,
    limits: Option<&PySpectralGeomLimits>,
) -> PyResult<PyPrimalLowerBoundCertificate> {
    let limits = limits_or_default(limits);
    py.detach(|| native::evaluate_calibrated_tripod(&tensor.0, limits))
        .map(PyPrimalLowerBoundCertificate)
        .map_err(tcs_error)
}

/// Evaluate a star under an externally supplied full-set cost.
#[pyfunction]
#[pyo3(signature = (tensor, arm_lengths, shared_cost, *, limits=None))]
fn evaluate_calibrated_star_tree(
    py: Python<'_>,
    tensor: &PyWeightedHypergraphTensor,
    arm_lengths: Vec<Rational>,
    shared_cost: Rational,
    limits: Option<&PySpectralGeomLimits>,
) -> PyResult<PyPrimalLowerBoundCertificate> {
    let arm_lengths = rationals(arm_lengths);
    let limits = limits_or_default(limits);
    py.detach(|| {
        native::evaluate_calibrated_star_tree(&tensor.0, arm_lengths, shared_cost.0, limits)
    })
    .map(PyPrimalLowerBoundCertificate)
    .map_err(tcs_error)
}

/// Evaluate a star with explicit costs for higher-order subsets.
#[pyfunction]
#[pyo3(signature = (tensor, arm_lengths, subset_costs, *, limits=None))]
fn evaluate_calibrated_star_tree_with_subset_costs(
    py: Python<'_>,
    tensor: &PyWeightedHypergraphTensor,
    arm_lengths: Vec<Rational>,
    subset_costs: &Bound<'_, PyMapping>,
    limits: Option<&PySpectralGeomLimits>,
) -> PyResult<PyPrimalLowerBoundCertificate> {
    let arm_lengths = rationals(arm_lengths);
    let subset_costs = read_subset_costs(subset_costs, tensor.0.site_count())?;
    let limits = limits_or_default(limits);
    py.detach(|| {
        native::evaluate_calibrated_star_tree_with_subset_costs(
            &tensor.0,
            arm_lengths,
            subset_costs,
            limits,
        )
    })
    .map(PyPrimalLowerBoundCertificate)
    .map_err(tcs_error)
}

/// Prove a linear upper bound or return an extremal witness for the relaxation.
#[pyfunction]
#[pyo3(signature = (target, upper_bound, profile, *, extra_constraints=None, limits=None))]
fn prove_linear_bound_lp(
    py: Python<'_>,
    target: &PyLinearSpectralExpr,
    upper_bound: Rational,
    profile: &PyAxiomProfile,
    extra_constraints: Option<Vec<LinearConstraintInput<'_>>>,
    limits: Option<&PySpectralGeomLimits>,
) -> PyResult<PyLinearProofOutcome> {
    let extra_constraints = extra_constraints
        .unwrap_or_default()
        .into_iter()
        .map(|(axiom, label, lhs, rhs, is_equality)| {
            Ok(native::LinearConstraintMeta {
                axiom: axiom_id(&axiom)?,
                label,
                lhs: lhs.0.clone(),
                rhs: rhs.0,
                is_equality,
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    let limits = limits_or_default(limits);
    py.detach(|| {
        native::prove_linear_bound_lp(
            &target.0,
            upper_bound.0,
            &profile.0,
            &extra_constraints,
            limits,
        )
    })
    .map(PyLinearProofOutcome)
    .map_err(tcs_error)
}

/// Search the exact cone of CAT(0) quadrilateral inequalities and squares.
#[pyfunction]
#[pyo3(signature = (site_count, target_nonnegative, profile, *, limits=None))]
fn prove_quadratic_cat0_inequality_sos(
    py: Python<'_>,
    site_count: usize,
    target_nonnegative: &Bound<'_, PyAny>,
    profile: &PyAxiomProfile,
    limits: Option<&PySpectralGeomLimits>,
) -> PyResult<Option<PyNonlinearMetricCertificate>> {
    let target_nonnegative = read_polynomial(target_nonnegative)?;
    let limits = limits_or_default(limits);
    py.detach(|| {
        native::prove_quadratic_cat0_inequality_sos(
            site_count,
            &target_nonnegative,
            &profile.0,
            limits,
        )
    })
    .map(|certificate| certificate.map(PyNonlinearMetricCertificate))
    .map_err(tcs_error)
}

/// Prove a metric inequality, find an exact counterexample, or report an inconclusive query.
#[pyfunction]
#[pyo3(signature = (site_count, target_nonnegative, profile, *, normalize_edge=None, extra_constraints=None, backend="nlsat", limits=None))]
fn prove_metric_inequality_smt(
    site_count: usize,
    target_nonnegative: &Bound<'_, PyAny>,
    profile: &PyAxiomProfile,
    normalize_edge: Option<(usize, usize)>,
    extra_constraints: Option<Vec<MetricConstraintInput<'_>>>,
    backend: &str,
    limits: Option<&PySpectralGeomLimits>,
) -> PyResult<PyMetricProofOutcome> {
    let backend = match backend {
        "nlsat" => SmtBackend::Nlsat,
        "cad" => SmtBackend::Cad,
        _ => return Err(PyValueError::new_err("backend must be nlsat or cad")),
    };
    let py = target_nonnegative.py();
    let target_nonnegative = read_polynomial(target_nonnegative)?;
    let extra_constraints = extra_constraints
        .unwrap_or_default()
        .into_iter()
        .map(|(label, lhs, op)| Ok((label, read_polynomial(&lhs)?, relation_operator(&op)?)))
        .collect::<PyResult<Vec<_>>>()?;
    let limits = limits_or_default(limits);
    py.detach(|| {
        native::prove_metric_inequality_smt(
            site_count,
            &target_nonnegative,
            &profile.0,
            normalize_edge,
            &extra_constraints,
            backend,
            limits,
        )
    })
    .map(PyMetricProofOutcome)
    .map_err(tcs_error)
}

/// Prove a linear bound or check an LP extremal witness against nonlinear axioms.
#[pyfunction]
#[pyo3(signature = (target, upper_bound, profile, *, limits=None))]
fn prove_linear_or_separate_cegar(
    py: Python<'_>,
    target: &PyLinearSpectralExpr,
    upper_bound: Rational,
    profile: &PyAxiomProfile,
    limits: Option<&PySpectralGeomLimits>,
) -> PyResult<PyCegarOutcome> {
    let limits = limits_or_default(limits);
    py.detach(|| {
        native::prove_linear_or_separate_cegar(&target.0, upper_bound.0, &profile.0, limits)
    })
    .map(PyCegarOutcome)
    .map_err(tcs_error)
}

/// Evaluate the calibrated rectangular matrix-multiplication formula exactly.
#[pyfunction]
fn rectangular_mm_exponent(
    py: Python<'_>,
    a: Rational,
    b: Rational,
    c: Rational,
) -> PyResult<Py<PyAny>> {
    let value = py
        .detach(|| native::rectangular_mm_exponent(&a.0, &b.0, &c.0))
        .map_err(tcs_error)?;
    fraction(py, &value)
}

struct Rational(BigRational);

impl<'a, 'py> FromPyObject<'a, 'py> for Rational {
    type Error = PyErr;
    fn extract(value: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        rational(&value).map(Self)
    }
}

type WeightedSubset = (Vec<usize>, Rational);
type LinearConstraintInput<'py> = (
    String,
    String,
    PyRef<'py, PyLinearSpectralExpr>,
    Rational,
    bool,
);
type LinearConstraintView = (String, String, PyLinearSpectralExpr, Py<PyAny>, bool);
type MetricConstraintInput<'py> = (String, Bound<'py, PyAny>, String);
type ViolationView = (String, String, Py<PyAny>);

fn limits_or_default(limits: Option<&PySpectralGeomLimits>) -> SpectralGeomLimits {
    limits.map(|limits| limits.0).unwrap_or_default()
}

fn rationals(values: Vec<Rational>) -> Vec<BigRational> {
    values.into_iter().map(|value| value.0).collect()
}

fn read_subset_costs(
    items: &Bound<'_, PyMapping>,
    site_count: usize,
) -> PyResult<BTreeMap<u16, BigRational>> {
    let mut costs = BTreeMap::new();
    for item in items.items()?.iter() {
        let (sites, cost) = item.extract::<WeightedSubset>()?;
        let mask = native::subset_mask(site_count, &sites).map_err(tcs_error)?;
        if costs.insert(mask, cost.0).is_some() {
            return Err(PyValueError::new_err("duplicate calibrated subset"));
        }
    }
    Ok(costs)
}

fn subset_terms(terms: Vec<WeightedSubset>) -> impl Iterator<Item = (Vec<usize>, BigRational)> {
    terms.into_iter().map(|(sites, weight)| (sites, weight.0))
}

fn subset_map<'py, T, U: IntoPyObject<'py>>(
    py: Python<'py>,
    values: &BTreeMap<u16, T>,
    convert: impl Fn(Python<'py>, &T) -> PyResult<U>,
) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    for (&mask, value) in values {
        let key = PyTuple::new(py, native::mask_vertices(mask))?;
        result.set_item(key, convert(py, value)?)?;
    }
    Ok(result)
}

fn fraction_map<'py>(
    py: Python<'py>,
    values: &BTreeMap<u16, BigRational>,
) -> PyResult<Bound<'py, PyDict>> {
    subset_map(py, values, fraction)
}

fn linear_constraint_view(
    py: Python<'_>,
    row: &native::LinearConstraintMeta,
) -> PyResult<LinearConstraintView> {
    Ok((
        row.axiom.tag(),
        row.label.clone(),
        PyLinearSpectralExpr(row.lhs.clone()),
        fraction(py, &row.rhs)?,
        row.is_equality,
    ))
}

fn axiom_id(tag: &str) -> PyResult<AxiomId> {
    let fixed = [
        AxiomId::NonNegativity,
        AxiomId::Normalization,
        AxiomId::SubsetMonotonicity,
        AxiomId::WireTriangleInequality,
        AxiomId::Subadditivity,
        AxiomId::FlatteningCutBound,
        AxiomId::EuclideanTrianglePerimeter,
        AxiomId::Cat0Ptolemy,
        AxiomId::Cat0Quad,
        AxiomId::CalibratedTripod,
    ];
    let gram = tag
        .strip_prefix("euclidean_gram_psd_")
        .and_then(|s| s.strip_suffix('d'))
        .and_then(|s| s.parse().ok())
        .map(AxiomId::EuclideanGramPsd);
    fixed
        .into_iter()
        .chain(gram)
        .find(|id| id.tag() == tag)
        .ok_or_else(|| PyValueError::new_err(format!("unknown spectral-geometry axiom: {tag}")))
}

fn check_site_cap(k: usize) -> PyResult<()> {
    if k > native::MAX_SUPPORTED_SITES {
        return Err(PyValueError::new_err(format!(
            "site count must be at most {}",
            native::MAX_SUPPORTED_SITES
        )));
    }
    Ok(())
}

fn subset_indices(mask: u16) -> String {
    native::mask_vertices(mask)
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",")
}

fn spectral_form_latex(form: &native::LinearSpectralExpr) -> String {
    let mut body = String::new();
    if !form.constant().is_zero() {
        body.push_str(&rational_latex(form.constant()));
    }
    for (&mask, coefficient) in form.coefficients() {
        let magnitude = coefficient.abs();
        if coefficient.is_negative() {
            body.push_str(if body.is_empty() { "-" } else { " - " });
        } else if !body.is_empty() {
            body.push_str(" + ");
        }
        if !magnitude.is_one() {
            body.push_str(&rational_latex(&magnitude));
            body.push_str(r"\,");
        }
        body.push_str(if mask.count_ones() == 2 {
            "d"
        } else {
            r"\delta"
        });
        body.push_str("_{");
        body.push_str(&subset_indices(mask));
        body.push('}');
    }
    if body.is_empty() {
        body.push('0');
    }
    inline_math(&body)
}

fn site_labels(count: usize) -> Vec<String> {
    (0..count).map(|site| format!("Site {site}")).collect()
}

fn tensor_diagram(
    tensor: &native::WeightedHypergraphTensor,
    mut nodes: Vec<String>,
    title: &str,
) -> String {
    const DISPLAYED_SUBSETS: usize = 18;
    let mut edges = Vec::new();
    for (&mask, weight) in tensor.weights().iter().take(DISPLAYED_SUBSETS) {
        let vertices = native::mask_vertices(mask);
        if let [i, j] = vertices.as_slice() {
            edges.push((*i, *j, weight.to_string(), svg::Arrow::Undirected));
        } else {
            let hyperedge = nodes.len();
            nodes.push(format!("Hyperedge (w={weight})"));
            edges.extend(
                vertices
                    .into_iter()
                    .map(|site| (site, hyperedge, String::new(), svg::Arrow::Undirected)),
            );
        }
    }
    if tensor.weights().len() > DISPLAYED_SUBSETS {
        nodes.push(format!(
            "+{} hidden subsets",
            tensor.weights().len() - DISPLAYED_SUBSETS
        ));
    }
    svg::directed_graph_svg(title, &nodes, &edges, &[])
}

fn placement_diagram(
    certificate: &native::PrimalLowerBoundCertificate,
) -> symrs_tcs::Result<String> {
    match &certificate.placement {
        Placement::Euclidean {
            dimension: 2,
            coordinates,
        } => {
            let points = coordinates
                .iter()
                .map(|point| (point[0].clone(), point[1].clone()))
                .collect::<Vec<_>>();
            let (_, _, hull) =
                native::intrinsic_volume_2d(&points, certificate.ratio_ball.precision())?;
            Ok(planar_diagram(&points, &hull))
        }
        Placement::Euclidean {
            dimension,
            coordinates,
        } => {
            let nodes = coordinates
                .iter()
                .enumerate()
                .map(|(i, point)| {
                    let values = point
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join(", ");
                    format!("{i}: ({values})")
                })
                .collect();
            Ok(tensor_diagram(
                &certificate.tensor,
                nodes,
                &format!("Euclidean placement ({dimension}D)"),
            ))
        }
        Placement::CalibratedMetric { label, .. } => {
            let mut nodes = vec![("Center".to_owned(), None)];
            nodes.extend(
                site_labels(certificate.tensor.site_count())
                    .into_iter()
                    .map(|site| (site, Some(0))),
            );
            Ok(svg::tree_svg(label, &nodes))
        }
    }
}

fn planar_diagram(points: &[(BigRational, BigRational)], hull: &[usize]) -> String {
    let xs = points.iter().map(|p| &p.0);
    let ys = points.iter().map(|p| &p.1);
    let min_x = xs.clone().min().expect("certified placement is nonempty");
    let min_y = ys.clone().min().expect("certified placement is nonempty");
    let x_range = xs.max().unwrap() - min_x;
    let y_range = ys.max().unwrap() - min_y;
    let scale = x_range.max(y_range);
    let normalize = |x: &BigRational, y: &BigRational| {
        let unit_x = ((x - min_x) / &scale).to_f64().expect("unit coordinate");
        let unit_y = ((y - min_y) / &scale).to_f64().expect("unit coordinate");
        (unit_x, unit_y)
    };
    let mut labels = BTreeMap::<_, Vec<usize>>::new();
    for (i, position) in points.iter().enumerate() {
        labels.entry(position).or_default().push(i);
    }
    let vertices = hull
        .iter()
        .map(|&i| normalize(&points[i].0, &points[i].1))
        .collect::<Vec<_>>();
    let sites = labels
        .into_iter()
        .map(|((x, y), sites)| {
            let (unit_x, unit_y) = normalize(x, y);
            let indices = sites
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            let exact = format!("Sites {indices}: ({x}, {y})");
            (unit_x, unit_y, indices, exact)
        })
        .collect::<Vec<_>>();
    svg::convex_hull_svg(
        "Euclidean placement and exact convex hull",
        &sites,
        &vertices,
    )
}
