//! Exact Master and Akra–Bazzi asymptotics, factor-revealing linear programs,
//! and Chernoff, local-lemma, and Shearer probability bounds.

use num_rational::BigRational;
use num_traits::{One, Zero};
use pyo3::exceptions::{PyOverflowError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use symrs::{
    BoundednessCertificate as NativeBoundednessCertificate,
    InfeasibilityCertificate as NativeInfeasibilityCertificate, LinearProgramError,
    LinearProgramLimits as NativeLinearProgramLimits,
    LinearProgramOutcome as NativeLinearProgramOutcome,
    OptimalityCertificate as NativeOptimalityCertificate,
    StandardFormLinearProgram as NativeLinearProgram,
    UnboundednessCertificate as NativeUnboundednessCertificate,
};
use symrs_tcs::algorithms as native;

use crate::coerce::{Scalar, Variable, fraction, items, rational};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex};
use crate::display::html;

use super::{PyTcsLimits, limits_or_default, tcs_error};

const PREVIEW_ROWS: usize = 12;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<LinearProgramLimits>()?;
    module.add_class::<BoundednessCertificate>()?;
    module.add_class::<OptimalityCertificate>()?;
    module.add_class::<InfeasibilityCertificate>()?;
    module.add_class::<UnboundednessCertificate>()?;
    module.add_class::<LinearProgramOutcome>()?;
    module.add_class::<StandardFormLinearProgram>()?;
    module.add_class::<RecurrenceBranch>()?;
    module.add_class::<CriticalExponent>()?;
    module.add_class::<GrowthPower>()?;
    module.add_class::<LogFactor>()?;
    module.add_class::<ThetaBound>()?;
    module.add_class::<RecurrenceSolution>()?;
    module.add_class::<Tail>()?;
    module.add_class::<ChernoffTilt>()?;
    module.add_class::<ChernoffBound>()?;
    module.add_class::<ShearerCheck>()?;
    module.add_function(wrap_pyfunction!(certify_competitive_ratio, module)?)?;
    module.add_function(wrap_pyfunction!(deterministic_ski_rental, module)?)?;
    module.add_function(wrap_pyfunction!(randomized_ski_rental, module)?)?;
    module.add_function(wrap_pyfunction!(greedy_set_cover, module)?)?;
    module.add_function(wrap_pyfunction!(online_matching_harmonic, module)?)?;
    module.add_function(wrap_pyfunction!(online_matching_nested, module)?)?;
    module.add_function(wrap_pyfunction!(master_theorem, module)?)?;
    module.add_function(wrap_pyfunction!(akra_bazzi, module)?)?;
    module.add_function(wrap_pyfunction!(bernoulli_chernoff, module)?)?;
    module.add_function(wrap_pyfunction!(rademacher_chernoff, module)?)?;
    module.add_function(wrap_pyfunction!(poisson_chernoff, module)?)?;
    module.add_function(wrap_pyfunction!(sub_gaussian_chernoff, module)?)?;
    module.add_function(wrap_pyfunction!(symmetric_local_lemma, module)?)?;
    module.add_function(wrap_pyfunction!(asymmetric_local_lemma, module)?)?;
    module.add_function(wrap_pyfunction!(shearer_check, module)?)?;
    module.add_function(wrap_pyfunction!(paley_zygmund_bound, module)?)
}

/// Resource budgets for the exact rational simplex behind certification.
///
/// Parameters
/// ----------
/// max_variables : int, optional
///     Maximum number of nonnegative decision variables (default 64).
/// max_constraints : int, optional
///     Maximum number of equality constraints (default 128).
/// max_pivots : int, optional
///     Maximum number of Bland-simplex pivots (default 20,000).
/// max_tableau_cells : int, optional
///     Maximum tableau scalar count (default 32,768).
/// max_coefficient_bits : int, optional
///     Maximum numerator or denominator bit length (default 8,192).
#[pyclass(
    frozen,
    eq,
    name = "LinearProgramLimits",
    module = "symrs.tcs.algorithms"
)]
#[derive(Clone, Copy, PartialEq, Eq)]
struct LinearProgramLimits(NativeLinearProgramLimits);

#[pymethods]
impl LinearProgramLimits {
    #[new]
    #[pyo3(signature = (*, max_variables=None, max_constraints=None, max_pivots=None, max_tableau_cells=None, max_coefficient_bits=None))]
    fn new(
        max_variables: Option<usize>,
        max_constraints: Option<usize>,
        max_pivots: Option<usize>,
        max_tableau_cells: Option<usize>,
        max_coefficient_bits: Option<u64>,
    ) -> Self {
        let defaults = NativeLinearProgramLimits::default();
        Self(NativeLinearProgramLimits {
            max_variables: max_variables.unwrap_or(defaults.max_variables),
            max_constraints: max_constraints.unwrap_or(defaults.max_constraints),
            max_pivots: max_pivots.unwrap_or(defaults.max_pivots),
            max_tableau_cells: max_tableau_cells.unwrap_or(defaults.max_tableau_cells),
            max_coefficient_bits: max_coefficient_bits.unwrap_or(defaults.max_coefficient_bits),
        })
    }

    /// Maximum number of nonnegative decision variables.
    #[getter]
    fn max_variables(&self) -> usize {
        self.0.max_variables
    }

    /// Maximum number of equality constraints.
    #[getter]
    fn max_constraints(&self) -> usize {
        self.0.max_constraints
    }

    /// Maximum number of Bland-simplex pivots.
    #[getter]
    fn max_pivots(&self) -> usize {
        self.0.max_pivots
    }

    /// Maximum tableau scalar count.
    #[getter]
    fn max_tableau_cells(&self) -> usize {
        self.0.max_tableau_cells
    }

    /// Maximum numerator or denominator bit length of exact rationals.
    #[getter]
    fn max_coefficient_bits(&self) -> u64 {
        self.0.max_coefficient_bits
    }

    fn __repr__(&self) -> String {
        format!(
            "LinearProgramLimits(max_variables={}, max_constraints={}, max_pivots={}, max_tableau_cells={}, max_coefficient_bits={})",
            self.0.max_variables,
            self.0.max_constraints,
            self.0.max_pivots,
            self.0.max_tableau_cells,
            self.0.max_coefficient_bits
        )
    }
    /// Render the exact simplex resource budgets.
    fn _repr_html_(&self) -> String {
        html::card(
            "LinearProgramLimits",
            "Exact simplex resource budgets",
            &[
                ("Maximum variables", self.0.max_variables.to_string()),
                ("Maximum constraints", self.0.max_constraints.to_string()),
                ("Maximum pivots", self.0.max_pivots.to_string()),
                (
                    "Maximum tableau cells",
                    self.0.max_tableau_cells.to_string(),
                ),
                (
                    "Maximum coefficient bits",
                    self.0.max_coefficient_bits.to_string(),
                ),
            ],
        )
    }
}

/// Dual multipliers and the matching objective upper bound.
///
/// Parameters
/// ----------
/// dual_multipliers : sequence of int or Fraction
///     Exact unrestricted multipliers for the equality constraints.
/// objective_upper_bound : int or Fraction
///     Exact bound ``b^T y`` valid for every feasible objective value.
#[pyclass(
    frozen,
    eq,
    name = "BoundednessCertificate",
    module = "symrs.tcs.algorithms"
)]
#[derive(Clone, PartialEq, Eq)]
struct BoundednessCertificate(NativeBoundednessCertificate);

#[pymethods]
impl BoundednessCertificate {
    #[new]
    #[pyo3(signature = (dual_multipliers, objective_upper_bound))]
    fn new(
        dual_multipliers: &Bound<'_, PyAny>,
        objective_upper_bound: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        Ok(Self(NativeBoundednessCertificate {
            dual_multipliers: rationals(dual_multipliers)?,
            objective_upper_bound: rational(objective_upper_bound)?,
        }))
    }

    /// Exact unrestricted multipliers for the equality constraints.
    #[getter]
    fn dual_multipliers(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, &self.0.dual_multipliers)
    }

    /// Exact upper bound on every feasible objective value.
    #[getter]
    fn objective_upper_bound(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.objective_upper_bound)
    }

    fn __repr__(&self) -> String {
        format!(
            "BoundednessCertificate(dual_multipliers=[{}], objective_upper_bound={})",
            rationals_repr(&self.0.dual_multipliers),
            self.0.objective_upper_bound
        )
    }
    /// Render the claimed dual bound and a bounded multiplier preview.
    fn _repr_html_(&self) -> String {
        boundedness_certificate_html(&self.0)
    }
}

/// A primal point and matching dual bound proving exact optimality.
///
/// Parameters
/// ----------
/// primal : sequence of int or Fraction
///     Exact nonnegative primal solution.
/// objective_value : int or Fraction
///     Exact objective value ``c^T x``.
/// dual_multipliers : sequence of int or Fraction
///     Exact unrestricted multipliers for the equality constraints.
/// objective_upper_bound : int or Fraction
///     Exact dual bound ``b^T y`` attained at the primal value.
///
/// Notes
/// -----
/// The `boundedness` attribute exposes the dual pair as a
/// `BoundednessCertificate`.
#[pyclass(
    frozen,
    eq,
    name = "OptimalityCertificate",
    module = "symrs.tcs.algorithms"
)]
#[derive(Clone, PartialEq, Eq)]
struct OptimalityCertificate(NativeOptimalityCertificate);

#[pymethods]
impl OptimalityCertificate {
    #[new]
    #[pyo3(signature = (primal, objective_value, dual_multipliers, objective_upper_bound))]
    fn new(
        primal: &Bound<'_, PyAny>,
        objective_value: &Bound<'_, PyAny>,
        dual_multipliers: &Bound<'_, PyAny>,
        objective_upper_bound: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        Ok(Self(NativeOptimalityCertificate {
            primal: rationals(primal)?,
            objective_value: rational(objective_value)?,
            boundedness: NativeBoundednessCertificate {
                dual_multipliers: rationals(dual_multipliers)?,
                objective_upper_bound: rational(objective_upper_bound)?,
            },
        }))
    }

    /// Exact nonnegative primal solution.
    #[getter]
    fn primal(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, &self.0.primal)
    }

    /// Exact objective value ``c^T x``.
    #[getter]
    fn objective_value(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.objective_value)
    }

    /// The dual upper-bound certificate.
    #[getter]
    fn boundedness(&self) -> BoundednessCertificate {
        BoundednessCertificate(self.0.boundedness.clone())
    }

    fn __repr__(&self) -> String {
        format!(
            "OptimalityCertificate(primal=[{}], objective_value={})",
            rationals_repr(&self.0.primal),
            self.0.objective_value
        )
    }
    /// Render the primal point, objective value, and dual bound.
    fn _repr_html_(&self) -> String {
        optimality_certificate_html(&self.0)
    }
}

/// Unrestricted multipliers proving that no nonnegative solution exists.
///
/// Parameters
/// ----------
/// multipliers : sequence of int or Fraction
///     Exact Farkas multipliers with ``A^T y >= 0`` and ``b^T y < 0``.
#[pyclass(
    frozen,
    eq,
    name = "InfeasibilityCertificate",
    module = "symrs.tcs.algorithms"
)]
#[derive(Clone, PartialEq, Eq)]
struct InfeasibilityCertificate(NativeInfeasibilityCertificate);

#[pymethods]
impl InfeasibilityCertificate {
    #[new]
    fn new(multipliers: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(NativeInfeasibilityCertificate {
            multipliers: rationals(multipliers)?,
        }))
    }

    /// Exact Farkas multipliers.
    #[getter]
    fn multipliers(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, &self.0.multipliers)
    }

    fn __repr__(&self) -> String {
        format!(
            "InfeasibilityCertificate(multipliers=[{}])",
            rationals_repr(&self.0.multipliers)
        )
    }
    /// Render the Farkas multipliers with a bounded preview.
    fn _repr_html_(&self) -> String {
        infeasibility_certificate_html(&self.0)
    }
}

/// A feasible point and an improving nonnegative recession direction.
///
/// Parameters
/// ----------
/// feasible_point : sequence of int or Fraction
///     Exact feasible point satisfying ``A x = b`` and ``x >= 0``.
/// improving_ray : sequence of int or Fraction
///     Exact direction with ``A d = 0``, ``d >= 0``, and ``c^T d > 0``.
/// initial_objective : int or Fraction
///     Exact objective ``c^T x_0`` at the feasible point.
/// objective_improvement : int or Fraction
///     Exact objective increase ``c^T d`` per ray unit.
#[pyclass(
    frozen,
    eq,
    name = "UnboundednessCertificate",
    module = "symrs.tcs.algorithms"
)]
#[derive(Clone, PartialEq, Eq)]
struct UnboundednessCertificate(NativeUnboundednessCertificate);

#[pymethods]
impl UnboundednessCertificate {
    #[new]
    #[pyo3(signature = (feasible_point, improving_ray, initial_objective, objective_improvement))]
    fn new(
        feasible_point: &Bound<'_, PyAny>,
        improving_ray: &Bound<'_, PyAny>,
        initial_objective: &Bound<'_, PyAny>,
        objective_improvement: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        Ok(Self(NativeUnboundednessCertificate {
            feasible_point: rationals(feasible_point)?,
            improving_ray: rationals(improving_ray)?,
            initial_objective: rational(initial_objective)?,
            objective_improvement: rational(objective_improvement)?,
        }))
    }

    /// Exact feasible point satisfying ``A x = b`` and ``x >= 0``.
    #[getter]
    fn feasible_point(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, &self.0.feasible_point)
    }

    /// Exact improving direction with ``A d = 0``, ``d >= 0``, and ``c^T d > 0``.
    #[getter]
    fn improving_ray(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, &self.0.improving_ray)
    }

    /// Exact objective at the feasible point.
    #[getter]
    fn initial_objective(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.initial_objective)
    }

    /// Exact objective increase per ray unit.
    #[getter]
    fn objective_improvement(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.objective_improvement)
    }

    fn __repr__(&self) -> String {
        format!(
            "UnboundednessCertificate(feasible_point=[{}], improving_ray=[{}], initial_objective={}, objective_improvement={})",
            rationals_repr(&self.0.feasible_point),
            rationals_repr(&self.0.improving_ray),
            self.0.initial_objective,
            self.0.objective_improvement
        )
    }
    /// Render the feasible point, improving ray, and exact objective data.
    fn _repr_html_(&self) -> String {
        unboundedness_certificate_html(&self.0)
    }
}

/// Exact status of a standard-form linear program and its certificate.
///
/// Construct an outcome with :meth:`optimal`, :meth:`infeasible`, or
/// :meth:`unbounded` to check a certificate against a model.
#[pyclass(
    frozen,
    eq,
    name = "LinearProgramOutcome",
    module = "symrs.tcs.algorithms"
)]
#[derive(Clone, PartialEq)]
struct LinearProgramOutcome(NativeLinearProgramOutcome);

#[pymethods]
impl LinearProgramOutcome {
    /// Wrap an optimality certificate.
    #[staticmethod]
    fn optimal(certificate: &OptimalityCertificate) -> Self {
        Self(NativeLinearProgramOutcome::Optimal(certificate.0.clone()))
    }

    /// Wrap an infeasibility certificate.
    #[staticmethod]
    fn infeasible(certificate: &InfeasibilityCertificate) -> Self {
        Self(NativeLinearProgramOutcome::Infeasible(
            certificate.0.clone(),
        ))
    }

    /// Wrap an unboundedness certificate.
    #[staticmethod]
    fn unbounded(certificate: &UnboundednessCertificate) -> Self {
        Self(NativeLinearProgramOutcome::Unbounded(certificate.0.clone()))
    }

    /// One of ``"optimal"``, ``"infeasible"``, or ``"unbounded"``.
    #[getter]
    fn status(&self) -> &'static str {
        match &self.0 {
            NativeLinearProgramOutcome::Optimal(_) => "optimal",
            NativeLinearProgramOutcome::Infeasible(_) => "infeasible",
            NativeLinearProgramOutcome::Unbounded(_) => "unbounded",
        }
    }

    /// The optimality certificate, or None for another status.
    #[getter]
    fn optimal_certificate(&self) -> Option<OptimalityCertificate> {
        match &self.0 {
            NativeLinearProgramOutcome::Optimal(certificate) => {
                Some(OptimalityCertificate(certificate.clone()))
            }
            _ => None,
        }
    }

    /// The infeasibility certificate, or None for another status.
    #[getter]
    fn infeasibility_certificate(&self) -> Option<InfeasibilityCertificate> {
        match &self.0 {
            NativeLinearProgramOutcome::Infeasible(certificate) => {
                Some(InfeasibilityCertificate(certificate.clone()))
            }
            _ => None,
        }
    }

    /// The unboundedness certificate, or None for another status.
    #[getter]
    fn unboundedness_certificate(&self) -> Option<UnboundednessCertificate> {
        match &self.0 {
            NativeLinearProgramOutcome::Unbounded(certificate) => {
                Some(UnboundednessCertificate(certificate.clone()))
            }
            _ => None,
        }
    }

    fn __repr__(&self) -> String {
        format!("LinearProgramOutcome(status={:?})", self.status())
    }
    /// Render the stored status together with its certificate.
    fn _repr_html_(&self) -> String {
        let certificate = match &self.0 {
            NativeLinearProgramOutcome::Optimal(certificate) => {
                optimality_certificate_html(certificate)
            }
            NativeLinearProgramOutcome::Infeasible(certificate) => {
                infeasibility_certificate_html(certificate)
            }
            NativeLinearProgramOutcome::Unbounded(certificate) => {
                unboundedness_certificate_html(certificate)
            }
        };
        let mut out = html::card(
            "LinearProgramOutcome",
            "Stored standard-form status and certificate",
            &[("Status", self.status().to_owned())],
        );
        out.push_str(&certificate);
        out
    }
}

/// A standard-form exact rational maximization problem.
///
/// The model maximizes ``objective^T x`` subject to ``matrix x = rhs`` and
/// ``x >= 0``. Inequalities, free variables, and minimization must be
/// transformed by the caller into this form.
///
/// Parameters
/// ----------
/// matrix : sequence of sequence of int or Fraction
///     Exact equality-constraint coefficients.
/// rhs : sequence of int or Fraction
///     Exact right-hand side, one entry per constraint row.
/// objective : sequence of int or Fraction
///     Exact objective coefficients, one entry per decision variable.
#[pyclass(
    frozen,
    eq,
    name = "StandardFormLinearProgram",
    module = "symrs.tcs.algorithms"
)]
#[derive(Clone, PartialEq)]
struct StandardFormLinearProgram(NativeLinearProgram);

#[pymethods]
impl StandardFormLinearProgram {
    #[new]
    fn new(
        matrix: &Bound<'_, PyAny>,
        rhs: &Bound<'_, PyAny>,
        objective: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let model = NativeLinearProgram::new(
            rational_matrix(matrix)?,
            rationals(rhs)?,
            rationals(objective)?,
        )
        .map_err(linear_program_error)?;
        Ok(Self(model))
    }

    /// Number of nonnegative decision variables.
    #[getter]
    fn variable_count(&self) -> usize {
        self.0.variable_count()
    }

    /// Number of equality constraints.
    #[getter]
    fn constraint_count(&self) -> usize {
        self.0.constraint_count()
    }

    /// Solve the model with exact Bland simplex.
    #[pyo3(signature = (*, limits=None))]
    fn solve(
        &self,
        py: Python<'_>,
        limits: Option<&LinearProgramLimits>,
    ) -> PyResult<LinearProgramOutcome> {
        let limits = limits.map_or_else(NativeLinearProgramLimits::default, |limits| limits.0);
        py.detach(|| self.0.solve_with_limits(limits))
            .map(LinearProgramOutcome)
            .map_err(linear_program_error)
    }

    /// Recheck every feasibility and objective invariant of an outcome.
    #[pyo3(signature = (outcome, *, limits=None))]
    fn verify_outcome(
        &self,
        py: Python<'_>,
        outcome: &LinearProgramOutcome,
        limits: Option<&LinearProgramLimits>,
    ) -> PyResult<bool> {
        let limits = limits.map_or_else(NativeLinearProgramLimits::default, |limits| limits.0);
        py.detach(|| self.0.verify_outcome_with_limits(&outcome.0, limits))
            .map_err(linear_program_error)
    }

    /// Recheck an optimality certificate without constructing an outcome.
    #[pyo3(signature = (certificate, *, limits=None))]
    fn verify_optimality(
        &self,
        py: Python<'_>,
        certificate: &OptimalityCertificate,
        limits: Option<&LinearProgramLimits>,
    ) -> PyResult<bool> {
        let limits = limits.map_or_else(NativeLinearProgramLimits::default, |limits| limits.0);
        let outcome = NativeLinearProgramOutcome::Optimal(certificate.0.clone());
        py.detach(|| self.0.verify_outcome_with_limits(&outcome, limits))
            .map_err(linear_program_error)
    }

    fn __repr__(&self) -> String {
        format!(
            "StandardFormLinearProgram(variables={}, constraints={})",
            self.variable_count(),
            self.constraint_count()
        )
    }
    /// Render the standard-form dimensions and objective direction.
    fn _repr_html_(&self) -> String {
        html::card(
            "StandardFormLinearProgram",
            "Maximize c·x subject to A·x = b and x ≥ 0",
            &[
                ("Decision variables", self.0.variable_count().to_string()),
                (
                    "Equality constraints",
                    self.0.constraint_count().to_string(),
                ),
            ],
        )
    }
}

/// Solve a competitive-ratio model and independently verify its witness.
///
/// Returns an optimality certificate whose primal and dual values agree
/// exactly. Infeasible or unbounded models raise `ValueError` because they do
/// not certify a finite competitive ratio.
#[pyfunction]
#[pyo3(signature = (model, *, limits=None))]
fn certify_competitive_ratio(
    py: Python<'_>,
    model: &StandardFormLinearProgram,
    limits: Option<&LinearProgramLimits>,
) -> PyResult<OptimalityCertificate> {
    let limits = limits.map_or_else(NativeLinearProgramLimits::default, |limits| limits.0);
    py.detach(|| native::certify_competitive_ratio(&model.0, limits))
        .map(OptimalityCertificate)
        .map_err(tcs_error)
}

/// Factor-revealing LP for the deterministic ski-rental problem.
///
/// Rent costs one per day and a purchase costs `buy_cost`. The optimal
/// deterministic competitive ratio is `(2 * buy_cost - 1) / buy_cost`.
#[pyfunction]
#[pyo3(signature = (buy_cost, *, limits=None))]
fn deterministic_ski_rental(
    py: Python<'_>,
    buy_cost: usize,
    limits: Option<&PyTcsLimits>,
) -> PyResult<StandardFormLinearProgram> {
    let limits = limits_or_default(limits);
    py.detach(|| native::deterministic_ski_rental(buy_cost, limits))
        .map(StandardFormLinearProgram)
        .map_err(tcs_error)
}

/// Factor-revealing LP for randomized ski rental against an oblivious adversary.
///
/// For `buy_cost = 3` the exact optimal ratio is `27/19`. Dual multipliers
/// after the normalization row give the optimal purchase-day distribution.
#[pyfunction]
#[pyo3(signature = (buy_cost, *, limits=None))]
fn randomized_ski_rental(
    py: Python<'_>,
    buy_cost: usize,
    limits: Option<&PyTcsLimits>,
) -> PyResult<StandardFormLinearProgram> {
    let limits = limits_or_default(limits);
    py.detach(|| native::randomized_ski_rental(buy_cost, limits))
        .map(StandardFormLinearProgram)
        .map_err(tcs_error)
}

/// Factor-revealing LP for the tight greedy weighted set-cover charge bound.
///
/// For `n = 4` the optimum is `25/12`, attained by the primal weights
/// `1, 1/2, 1/3, 1/4`.
#[pyfunction]
#[pyo3(signature = (n, *, limits=None))]
fn greedy_set_cover(
    py: Python<'_>,
    n: usize,
    limits: Option<&PyTcsLimits>,
) -> PyResult<StandardFormLinearProgram> {
    let limits = limits_or_default(limits);
    py.detach(|| native::greedy_set_cover(n, limits))
        .map(StandardFormLinearProgram)
        .map_err(tcs_error)
}

/// Harmonic relaxation of divisible online matching on nested neighborhoods.
#[pyfunction]
#[pyo3(signature = (n, *, limits=None))]
fn online_matching_harmonic(
    py: Python<'_>,
    n: usize,
    limits: Option<&PyTcsLimits>,
) -> PyResult<StandardFormLinearProgram> {
    let limits = limits_or_default(limits);
    py.detach(|| native::online_matching_harmonic(n, limits))
        .map(StandardFormLinearProgram)
        .map_err(tcs_error)
}

/// Exact integral online-matching optimum on the nested-neighborhood distribution.
#[pyfunction]
#[pyo3(signature = (n, *, limits=None))]
fn online_matching_nested(
    py: Python<'_>,
    n: usize,
    limits: Option<&PyTcsLimits>,
) -> PyResult<StandardFormLinearProgram> {
    let limits = limits_or_default(limits);
    py.detach(|| native::online_matching_nested(n, limits))
        .map(StandardFormLinearProgram)
        .map_err(tcs_error)
}

/// One term ``weight * T(contraction * x)`` in a recurrence.
///
/// Parameters
/// ----------
/// weight : int or Fraction
///     Positive multiplicity of the branch.
/// contraction : int or Fraction
///     Positive rational contraction strictly between zero and one.
#[pyclass(frozen, eq, name = "RecurrenceBranch", module = "symrs.tcs.algorithms")]
#[derive(Clone, PartialEq, Eq)]
struct RecurrenceBranch(native::RecurrenceBranch);

#[pymethods]
impl RecurrenceBranch {
    #[new]
    fn new(weight: &Bound<'_, PyAny>, contraction: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(native::RecurrenceBranch {
            weight: rational(weight)?,
            contraction: rational(contraction)?,
        }))
    }

    /// Positive multiplicity of the branch.
    #[getter]
    fn weight(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.weight)
    }

    /// Positive rational contraction strictly between zero and one.
    #[getter]
    fn contraction(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.contraction)
    }

    fn __repr__(&self) -> String {
        format!(
            "RecurrenceBranch(weight={}, contraction={})",
            self.0.weight, self.0.contraction
        )
    }
    /// Render the exact branch weight and contraction.
    fn _repr_html_(&self) -> String {
        html::card(
            "RecurrenceBranch",
            "One term weight · T(contraction · x)",
            &[
                ("Weight", self.0.weight.to_string()),
                ("Contraction", self.0.contraction.to_string()),
            ],
        )
    }
}

/// Certificate for the unique real solution of ``sum(a_i b_i^p) = 1``.
///
/// Use :meth:`rational` for an exact root, or :meth:`isolated` for a strict
/// sign-changing rational bracket. Both forms are checkable with :meth:`verify`.
#[pyclass(frozen, eq, name = "CriticalExponent", module = "symrs.tcs.algorithms")]
#[derive(Clone, PartialEq, Eq)]
struct CriticalExponent(native::CriticalExponent);

#[pymethods]
impl CriticalExponent {
    /// An exact rational root.
    #[staticmethod]
    fn rational(exponent: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(native::CriticalExponent::Rational(rational(
            exponent,
        )?)))
    }

    /// A strict rational bracket with `lower < root < upper`.
    #[staticmethod]
    fn isolated(lower: &Bound<'_, PyAny>, upper: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(native::CriticalExponent::Isolated {
            lower: rational(lower)?,
            upper: rational(upper)?,
        }))
    }

    /// Either ``"rational"`` or ``"isolated"``.
    #[getter]
    fn kind(&self) -> &'static str {
        match &self.0 {
            native::CriticalExponent::Rational(_) => "rational",
            native::CriticalExponent::Isolated { .. } => "isolated",
        }
    }

    /// The exact root, or None for an isolated certificate.
    #[getter]
    fn exponent(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        match &self.0 {
            native::CriticalExponent::Rational(exponent) => fraction(py, exponent).map(Some),
            native::CriticalExponent::Isolated { .. } => Ok(None),
        }
    }

    /// The strict lower endpoint, or None for an exact root.
    #[getter]
    fn lower(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        match &self.0 {
            native::CriticalExponent::Isolated { lower, .. } => fraction(py, lower).map(Some),
            native::CriticalExponent::Rational(_) => Ok(None),
        }
    }

    /// The strict upper endpoint, or None for an exact root.
    #[getter]
    fn upper(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        match &self.0 {
            native::CriticalExponent::Isolated { upper, .. } => fraction(py, upper).map(Some),
            native::CriticalExponent::Rational(_) => Ok(None),
        }
    }

    /// Recheck the root or bracket by exact arithmetic.
    #[pyo3(signature = (branches, *, limits=None))]
    fn verify(
        &self,
        py: Python<'_>,
        branches: Vec<PyRef<'_, RecurrenceBranch>>,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<bool> {
        let branches = branches
            .iter()
            .map(|branch| branch.0.clone())
            .collect::<Vec<_>>();
        let limits = limits_or_default(limits);
        py.detach(|| self.0.verify(&branches, &limits))
            .map_err(tcs_error)
    }

    fn __repr__(&self) -> String {
        match &self.0 {
            native::CriticalExponent::Rational(exponent) => {
                format!("CriticalExponent.rational({exponent})")
            }
            native::CriticalExponent::Isolated { lower, upper } => {
                format!("CriticalExponent.isolated({lower}, {upper})")
            }
        }
    }
    /// Render the claimed root or isolated rational bracket.
    fn _repr_html_(&self) -> String {
        match &self.0 {
            native::CriticalExponent::Rational(exponent) => html::card(
                "CriticalExponent",
                "Claimed exact root of the characteristic equation",
                &[
                    ("Kind", "rational".to_owned()),
                    ("Exponent", exponent.to_string()),
                ],
            ),
            native::CriticalExponent::Isolated { lower, upper } => html::card(
                "CriticalExponent",
                "Claimed strict rational bracket around the characteristic root",
                &[
                    ("Kind", "isolated".to_owned()),
                    ("Lower endpoint", lower.to_string()),
                    ("Upper endpoint", upper.to_string()),
                    ("Bracket", format!("{lower} < p < {upper}")),
                ],
            ),
        }
    }
}

/// Polynomial factor of a tight asymptotic bound.
#[pyclass(frozen, eq, name = "GrowthPower", module = "symrs.tcs.algorithms")]
#[derive(Clone, PartialEq, Eq)]
struct GrowthPower(native::GrowthPower);

#[pymethods]
impl GrowthPower {
    /// An explicit rational power of the argument.
    #[staticmethod]
    fn rational(exponent: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(native::GrowthPower::Rational(rational(exponent)?)))
    }

    /// Use the certified critical exponent as the power.
    #[staticmethod]
    fn critical() -> Self {
        Self(native::GrowthPower::Critical)
    }

    /// Either ``"rational"`` or ``"critical"``.
    #[getter]
    fn kind(&self) -> &'static str {
        match &self.0 {
            native::GrowthPower::Rational(_) => "rational",
            native::GrowthPower::Critical => "critical",
        }
    }

    /// The explicit exponent, or None when the critical exponent is used.
    #[getter]
    fn exponent(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        match &self.0 {
            native::GrowthPower::Rational(exponent) => fraction(py, exponent).map(Some),
            native::GrowthPower::Critical => Ok(None),
        }
    }

    fn __repr__(&self) -> String {
        match &self.0 {
            native::GrowthPower::Rational(exponent) => format!("GrowthPower.rational({exponent})"),
            native::GrowthPower::Critical => "GrowthPower.critical()".to_owned(),
        }
    }
    /// Render the explicit power or the certified critical-exponent marker.
    fn _repr_html_(&self) -> String {
        match &self.0 {
            native::GrowthPower::Rational(exponent) => html::card(
                "GrowthPower",
                "Explicit rational power of the recurrence argument",
                &[
                    ("Kind", "rational".to_owned()),
                    ("Exponent", exponent.to_string()),
                ],
            ),
            native::GrowthPower::Critical => html::card(
                "GrowthPower",
                "Critical exponent supplied by the certified recurrence",
                &[
                    ("Kind", "critical".to_owned()),
                    ("Exponent", "critical exponent".to_owned()),
                ],
            ),
        }
    }
}

/// Factor multiplying the polynomial part of a tight asymptotic bound.
#[pyclass(frozen, eq, name = "LogFactor", module = "symrs.tcs.algorithms")]
#[derive(Clone, PartialEq, Eq)]
struct LogFactor(native::LogFactor);

#[pymethods]
impl LogFactor {
    /// ``log(x) ** exponent``; zero gives no logarithmic factor.
    #[staticmethod]
    fn power(exponent: &Bound<'_, PyAny>) -> PyResult<Self> {
        Ok(Self(native::LogFactor::Power(rational(exponent)?)))
    }

    /// ``log(log(x))``.
    #[staticmethod]
    fn log_log() -> Self {
        Self(native::LogFactor::LogLog)
    }

    /// Either ``"power"`` or ``"log_log"``.
    #[getter]
    fn kind(&self) -> &'static str {
        match &self.0 {
            native::LogFactor::Power(_) => "power",
            native::LogFactor::LogLog => "log_log",
        }
    }

    /// The exact logarithmic exponent (int or Fraction), or None for ``log(log(x))``.
    #[getter]
    fn exponent(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        match &self.0 {
            native::LogFactor::Power(exponent) if exponent.is_integer() => Ok(Some(
                exponent
                    .numer()
                    .clone()
                    .into_pyobject(py)?
                    .into_any()
                    .unbind(),
            )),
            native::LogFactor::Power(exponent) => fraction(py, exponent).map(Some),
            native::LogFactor::LogLog => Ok(None),
        }
    }

    fn __repr__(&self) -> String {
        log_factor_repr(&self.0)
    }
    /// Render the logarithmic factor of the asymptotic bound.
    fn _repr_html_(&self) -> String {
        match &self.0 {
            native::LogFactor::Power(exponent) => html::card(
                "LogFactor",
                "Logarithmic factor of an asymptotic bound",
                &[
                    ("Kind", "power".to_owned()),
                    ("Exponent", exponent.to_string()),
                ],
            ),
            native::LogFactor::LogLog => html::card(
                "LogFactor",
                "Logarithmic factor of an asymptotic bound",
                &[
                    ("Kind", "log_log".to_owned()),
                    ("Factor", "log(log(x))".to_owned()),
                ],
            ),
        }
    }
}

/// ``Theta(x**power * log_factor)`` as ``x`` tends to infinity.
///
/// Parameters
/// ----------
/// power : GrowthPower
///     Explicit power or the certified critical exponent.
/// log_factor : LogFactor
///     Logarithmic factor of the bound.
#[pyclass(frozen, eq, name = "ThetaBound", module = "symrs.tcs.algorithms")]
#[derive(Clone, PartialEq, Eq)]
struct ThetaBound(native::ThetaBound);

#[pymethods]
impl ThetaBound {
    #[new]
    fn new(power: &GrowthPower, log_factor: &LogFactor) -> Self {
        Self(native::ThetaBound {
            power: power.0.clone(),
            log_factor: log_factor.0.clone(),
        })
    }

    /// The polynomial power.
    #[getter]
    fn power(&self) -> GrowthPower {
        GrowthPower(self.0.power.clone())
    }

    /// The logarithmic factor.
    #[getter]
    fn log_factor(&self) -> LogFactor {
        LogFactor(self.0.log_factor.clone())
    }

    fn __repr__(&self) -> String {
        format!(
            "ThetaBound(power={}, log_factor={})",
            growth_power_repr(&self.0.power),
            log_factor_repr(&self.0.log_factor)
        )
    }
    /// Render the stored power and logarithmic factor as a growth class.
    fn _repr_html_(&self) -> String {
        html::card(
            "ThetaBound",
            "Tight asymptotic growth class",
            &[
                ("Growth", theta_text(&self.0)),
                ("Power", growth_power_text(&self.0.power)),
                ("Log factor", log_factor_text(&self.0.log_factor)),
            ],
        )
    }
}

/// A certified critical exponent, tight growth bound, and toll decomposition.
#[pyclass(
    frozen,
    eq,
    name = "RecurrenceSolution",
    module = "symrs.tcs.algorithms"
)]
#[derive(Clone, PartialEq, Eq)]
struct RecurrenceSolution(native::RecurrenceSolution);

#[pymethods]
impl RecurrenceSolution {
    /// The certified critical exponent.
    #[getter]
    fn critical_exponent(&self) -> CriticalExponent {
        CriticalExponent(self.0.critical_exponent().clone())
    }

    /// The tight asymptotic growth class.
    #[getter]
    fn theta(&self) -> ThetaBound {
        ThetaBound(self.0.theta().clone())
    }

    /// Closed form of ``integral_b^x g(u) / u^(p+1) du`` on ``x >= b``.
    ///
    /// The lower endpoint is one for regular tolls and ``e`` when a negative
    /// log power makes the integral from one diverge. An isolated root is
    /// represented symbolically by `exponent_parameter`, which must differ
    /// from `variable`.
    #[pyo3(signature = (variable, exponent_parameter, *, limits=None))]
    fn akra_bazzi_integral(
        &self,
        py: Python<'_>,
        variable: Variable,
        exponent_parameter: Variable,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<PyExpr> {
        let limits = limits_or_default(limits);
        py.detach(|| {
            self.0
                .akra_bazzi_integral(&variable.0, &exponent_parameter.0, &limits)
        })
        .map(PyExpr::from_expr)
        .map_err(tcs_error)
    }

    /// The Akra–Bazzi comparison function ``x^p * (1 + integral)``.
    #[pyo3(signature = (variable, exponent_parameter, *, limits=None))]
    fn akra_bazzi_expression(
        &self,
        py: Python<'_>,
        variable: Variable,
        exponent_parameter: Variable,
        limits: Option<&PyTcsLimits>,
    ) -> PyResult<PyExpr> {
        let limits = limits_or_default(limits);
        py.detach(|| {
            self.0
                .akra_bazzi_expression(&variable.0, &exponent_parameter.0, &limits)
        })
        .map(PyExpr::from_expr)
        .map_err(tcs_error)
    }

    fn __repr__(&self) -> String {
        format!(
            "RecurrenceSolution(critical_exponent={}, theta={})",
            critical_exponent_repr(self.0.critical_exponent()),
            theta_repr(self.0.theta())
        )
    }
    /// Render the certified exponent and tight growth class.
    fn _repr_html_(&self) -> String {
        html::card(
            "RecurrenceSolution",
            "Master/Akra–Bazzi recurrence analysis",
            &[
                (
                    "Critical exponent",
                    critical_exponent_text(self.0.critical_exponent()),
                ),
                ("Tight growth", theta_text(self.0.theta())),
            ],
        )
    }
}

/// Master analysis of ``T(x) = weight * T(x / divisor) + g(x)``.
///
/// `weight` must be positive and `divisor` must exceed one; both may be
/// rational. The toll is a finite sum of ``c * x^q * log(x)^k`` monomials with
/// nonnegative rational coefficients and rational powers.
#[pyfunction]
#[pyo3(signature = (weight, divisor, toll, variable, *, limits=None))]
fn master_theorem(
    py: Python<'_>,
    weight: &Bound<'_, PyAny>,
    divisor: &Bound<'_, PyAny>,
    toll: Scalar,
    variable: Variable,
    limits: Option<&PyTcsLimits>,
) -> PyResult<RecurrenceSolution> {
    let weight = rational(weight)?;
    let divisor = rational(divisor)?;
    let limits = limits_or_default(limits);
    py.detach(|| native::master_theorem(weight, divisor, &toll.0, &variable.0, &limits))
        .map(RecurrenceSolution)
        .map_err(tcs_error)
}

/// Akra–Bazzi analysis for weighted rational contractions.
///
/// The toll is a finite sum of ``c * x^q * log(x)^k`` monomials with
/// nonnegative rational coefficients; negative coefficients raise `ValueError`
/// and unsupported toll shapes raise `ValueError`. The critical exponent is
/// returned exactly when recognized, otherwise as a strict rational bracket.
#[pyfunction]
#[pyo3(signature = (branches, toll, variable, *, limits=None))]
fn akra_bazzi(
    py: Python<'_>,
    branches: Vec<PyRef<'_, RecurrenceBranch>>,
    toll: Scalar,
    variable: Variable,
    limits: Option<&PyTcsLimits>,
) -> PyResult<RecurrenceSolution> {
    let branches = branches
        .iter()
        .map(|branch| branch.0.clone())
        .collect::<Vec<_>>();
    let limits = limits_or_default(limits);
    py.detach(|| native::akra_bazzi(&branches, &toll.0, &variable.0, &limits))
        .map(RecurrenceSolution)
        .map_err(tcs_error)
}

/// The inclusive event bounded by a Chernoff argument.
#[pyclass(
    eq,
    eq_int,
    from_py_object,
    frozen,
    name = "Tail",
    module = "symrs.tcs.algorithms"
)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum Tail {
    Upper,
    Lower,
}

impl From<Tail> for native::Tail {
    fn from(tail: Tail) -> Self {
        match tail {
            Tail::Upper => Self::Upper,
            Tail::Lower => Self::Lower,
        }
    }
}

/// The tilt minimizing the Chernoff objective, or its limiting infimum.
#[pyclass(frozen, eq, name = "ChernoffTilt", module = "symrs.tcs.algorithms")]
#[derive(Clone, PartialEq, Eq)]
struct ChernoffTilt(native::ChernoffTilt);

#[pymethods]
impl ChernoffTilt {
    /// A finite optimal tilt.
    #[staticmethod]
    fn finite(value: Scalar) -> Self {
        Self(native::ChernoffTilt::Finite(value.0))
    }

    /// The infimum is approached as the tilt tends to negative infinity.
    #[staticmethod]
    fn negative_infinity() -> Self {
        Self(native::ChernoffTilt::NegativeInfinity)
    }

    /// The infimum is approached as the tilt tends to positive infinity.
    #[staticmethod]
    fn positive_infinity() -> Self {
        Self(native::ChernoffTilt::PositiveInfinity)
    }

    /// One of ``"finite"``, ``"negative_infinity"``, or ``"positive_infinity"``.
    #[getter]
    fn kind(&self) -> &'static str {
        match &self.0 {
            native::ChernoffTilt::Finite(_) => "finite",
            native::ChernoffTilt::NegativeInfinity => "negative_infinity",
            native::ChernoffTilt::PositiveInfinity => "positive_infinity",
        }
    }

    /// The finite tilt, or None at an infinite limit.
    #[getter]
    fn value(&self) -> Option<PyExpr> {
        match &self.0 {
            native::ChernoffTilt::Finite(value) => Some(PyExpr::from_expr(value.clone())),
            native::ChernoffTilt::NegativeInfinity | native::ChernoffTilt::PositiveInfinity => None,
        }
    }

    fn __repr__(&self) -> String {
        match &self.0 {
            native::ChernoffTilt::Finite(value) => format!("ChernoffTilt.finite({value})"),
            native::ChernoffTilt::NegativeInfinity => "ChernoffTilt.negative_infinity()".to_owned(),
            native::ChernoffTilt::PositiveInfinity => "ChernoffTilt.positive_infinity()".to_owned(),
        }
    }
    /// Render the finite optimal tilt or the limiting direction.
    fn _repr_html_(&self) -> String {
        html::card(
            "ChernoffTilt",
            "Tilt minimizing the Chernoff objective",
            &[
                ("Kind", self.kind().to_owned()),
                ("Tilt", chernoff_tilt_html(&self.0)),
            ],
        )
    }
}

/// An optimized Chernoff moment-generating-function upper bound.
#[pyclass(frozen, eq, name = "ChernoffBound", module = "symrs.tcs.algorithms")]
#[derive(Clone, PartialEq, Eq)]
struct ChernoffBound(native::ChernoffBound);

#[pymethods]
impl ChernoffBound {
    /// The minimizing tilt, or the limit giving the infimum.
    #[getter]
    fn tilt(&self) -> ChernoffTilt {
        ChernoffTilt(self.0.tilt.clone())
    }

    /// The optimized upper bound. This is not the exact tail probability.
    #[getter]
    fn probability_upper_bound(&self) -> PyExpr {
        PyExpr::from_expr(self.0.probability_upper_bound.clone())
    }

    fn __repr__(&self) -> String {
        format!(
            "ChernoffBound(tilt={}, probability_upper_bound={})",
            tilt_repr(&self.0.tilt),
            self.0.probability_upper_bound
        )
    }
    /// Render the optimized MGF bound exactly; this is not the tail probability.
    fn _repr_html_(&self) -> String {
        html::card(
            "ChernoffBound",
            "Optimized moment-generating-function upper bound (not the exact tail probability)",
            &[
                ("Tilt", chernoff_tilt_html(&self.0.tilt)),
                (
                    "Probability upper bound",
                    inline_math(&latex(&self.0.probability_upper_bound)),
                ),
            ],
        )
    }
}

/// Strict Shearer positivity on all induced subgraphs, or a rational obstruction.
#[pyclass(frozen, eq, name = "ShearerCheck", module = "symrs.tcs.algorithms")]
#[derive(Clone, PartialEq, Eq)]
struct ShearerCheck(native::ShearerCheck);

#[pymethods]
impl ShearerCheck {
    /// Either ``"positive"`` or ``"non_positive"``.
    #[getter]
    fn kind(&self) -> &'static str {
        match &self.0 {
            native::ShearerCheck::Positive { .. } => "positive",
            native::ShearerCheck::NonPositive { .. } => "non_positive",
        }
    }

    /// Whether every induced Shearer polynomial is strictly positive.
    #[getter]
    fn is_positive(&self) -> bool {
        matches!(&self.0, native::ShearerCheck::Positive { .. })
    }

    /// Lower bound on avoiding all events, or None for an obstruction.
    #[getter]
    fn avoidance_lower_bound(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        match &self.0 {
            native::ShearerCheck::Positive {
                avoidance_lower_bound,
            } => fraction(py, avoidance_lower_bound).map(Some),
            native::ShearerCheck::NonPositive { .. } => Ok(None),
        }
    }

    /// Indices of a nonpositive induced subset, or None when positive.
    #[getter]
    fn vertices(&self) -> Option<Vec<usize>> {
        match &self.0 {
            native::ShearerCheck::NonPositive { vertices, .. } => Some(vertices.clone()),
            native::ShearerCheck::Positive { .. } => None,
        }
    }

    /// The nonpositive induced polynomial, or None when positive.
    #[getter]
    fn polynomial(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        match &self.0 {
            native::ShearerCheck::NonPositive { polynomial, .. } => {
                fraction(py, polynomial).map(Some)
            }
            native::ShearerCheck::Positive { .. } => Ok(None),
        }
    }

    fn __repr__(&self) -> String {
        match &self.0 {
            native::ShearerCheck::Positive {
                avoidance_lower_bound,
            } => format!("ShearerCheck.positive({avoidance_lower_bound})"),
            native::ShearerCheck::NonPositive {
                vertices,
                polynomial,
            } => {
                format!("ShearerCheck.non_positive(vertices={vertices:?}, polynomial={polynomial})")
            }
        }
    }
    /// Render the positivity result or the nonpositive induced obstruction.
    fn _repr_html_(&self) -> String {
        match &self.0 {
            native::ShearerCheck::Positive {
                avoidance_lower_bound,
            } => html::card(
                "ShearerCheck",
                "Strict Shearer positivity on every induced subgraph",
                &[
                    ("Status", "positive".to_owned()),
                    ("Avoidance lower bound", avoidance_lower_bound.to_string()),
                ],
            ),
            native::ShearerCheck::NonPositive {
                vertices,
                polynomial,
            } => {
                let mut out = html::card(
                    "ShearerCheck",
                    "Nonpositive induced polynomial obstructing the Shearer criterion",
                    &[
                        ("Status", "non_positive".to_owned()),
                        ("Obstructing vertex count", vertices.len().to_string()),
                        ("Induced polynomial value", polynomial.to_string()),
                    ],
                );
                if !vertices.is_empty() {
                    let rows = vertices
                        .iter()
                        .take(PREVIEW_ROWS)
                        .map(|vertex| vec![vertex.to_string()])
                        .collect::<Vec<_>>();
                    out.push_str(&html::details(
                        &format!("Obstructing vertex set ({} vertices)", vertices.len()),
                        &html::table(&["Vertex"], &rows),
                    ));
                }
                out
            }
        }
    }
}

/// Optimize the exact Bernoulli Chernoff bound for a binomial sum.
///
/// `p` must lie in `[0, 1]`; the threshold is used as given with no lattice
/// rounding. Upper tails use `t >= 0` and lower tails `t <= 0`.
#[pyfunction]
fn bernoulli_chernoff(
    py: Python<'_>,
    trials: usize,
    p: &Bound<'_, PyAny>,
    threshold: &Bound<'_, PyAny>,
    tail: Tail,
) -> PyResult<ChernoffBound> {
    let p = rational(p)?;
    let threshold = rational(threshold)?;
    py.detach(|| native::bernoulli_chernoff(trials, &p, &threshold, tail.into()))
        .map(ChernoffBound)
        .map_err(tcs_error)
}

/// Optimize the exact Chernoff bound for a sum of independent fair signs.
///
/// The returned tilt refers to the `-1/+1` sign sum, not to a Bernoulli count.
#[pyfunction]
fn rademacher_chernoff(
    py: Python<'_>,
    terms: usize,
    threshold: &Bound<'_, PyAny>,
    tail: Tail,
) -> PyResult<ChernoffBound> {
    let threshold = rational(threshold)?;
    py.detach(|| native::rademacher_chernoff(terms, &threshold, tail.into()))
        .map(ChernoffBound)
        .map_err(tcs_error)
}

/// Optimize the exact Chernoff bound for a Poisson variable of given intensity.
#[pyfunction]
fn poisson_chernoff(
    py: Python<'_>,
    rate: &Bound<'_, PyAny>,
    threshold: &Bound<'_, PyAny>,
    tail: Tail,
) -> PyResult<ChernoffBound> {
    let rate = rational(rate)?;
    let threshold = rational(threshold)?;
    py.detach(|| native::poisson_chernoff(&rate, &threshold, tail.into()))
        .map(ChernoffBound)
        .map_err(tcs_error)
}

/// Optimize the quadratic sub-Gaussian MGF envelope on one tail half-line.
///
/// `variance_proxy` is the total `v` in `E exp(t X) <= exp(v t^2 / 2)`.
#[pyfunction]
fn sub_gaussian_chernoff(
    py: Python<'_>,
    variance_proxy: &Bound<'_, PyAny>,
    threshold: &Bound<'_, PyAny>,
    tail: Tail,
) -> PyResult<ChernoffBound> {
    let variance_proxy = rational(variance_proxy)?;
    let threshold = rational(threshold)?;
    py.detach(|| native::sub_gaussian_chernoff(&variance_proxy, &threshold, tail.into()))
        .map(ChernoffBound)
        .map_err(tcs_error)
}

/// Test the symmetric Lovász local lemma criterion `e p (d + 1) <= 1`.
///
/// The comparison with `1/e` uses certified rational brackets, not floats.
#[pyfunction]
#[pyo3(signature = (p, max_degree, *, limits=None))]
fn symmetric_local_lemma(
    py: Python<'_>,
    p: &Bound<'_, PyAny>,
    max_degree: usize,
    limits: Option<&PyTcsLimits>,
) -> PyResult<bool> {
    let p = rational(p)?;
    let limits = limits_or_default(limits);
    py.detach(|| native::symmetric_local_lemma(&p, max_degree, &limits))
        .map_err(tcs_error)
}

/// Verify an asymmetric Lovász local lemma witness exactly.
///
/// Checks `p_i <= x_i * product(1 - x_j, j adjacent to i)` at every vertex.
/// Edges are undirected; duplicates have no effect.
#[pyfunction]
#[pyo3(signature = (probabilities, edges, witness, *, limits=None))]
fn asymmetric_local_lemma(
    py: Python<'_>,
    probabilities: &Bound<'_, PyAny>,
    edges: Vec<(usize, usize)>,
    witness: &Bound<'_, PyAny>,
    limits: Option<&PyTcsLimits>,
) -> PyResult<bool> {
    let probabilities = rationals(probabilities)?;
    let witness = rationals(witness)?;
    let limits = limits_or_default(limits);
    py.detach(|| native::asymmetric_local_lemma(&probabilities, &edges, &witness, &limits))
        .map_err(tcs_error)
}

/// Test strict Shearer positivity on every induced subgraph.
///
/// A nonpositive result is an obstruction to the criterion, not a claim that
/// avoidance is impossible for a particular event family.
#[pyfunction]
#[pyo3(signature = (probabilities, edges, *, limits=None))]
fn shearer_check(
    py: Python<'_>,
    probabilities: &Bound<'_, PyAny>,
    edges: Vec<(usize, usize)>,
    limits: Option<&PyTcsLimits>,
) -> PyResult<ShearerCheck> {
    let probabilities = rationals(probabilities)?;
    let limits = limits_or_default(limits);
    py.detach(|| native::shearer_check(&probabilities, &edges, &limits))
        .map(ShearerCheck)
        .map_err(tcs_error)
}

/// Paley–Zygmund lower bound on `Pr(X > theta * E[X])`.
///
/// `theta` must lie in `[0, 1]`; unresolved moment conditions are attached to
/// the returned expression. `theta = 0` gives the second-moment bound on
/// `Pr(X > 0)`.
#[pyfunction]
fn paley_zygmund_bound(
    py: Python<'_>,
    mean: Scalar,
    second_moment: Scalar,
    theta: &Bound<'_, PyAny>,
) -> PyResult<PyExpr> {
    let theta = rational(theta)?;
    py.detach(|| native::paley_zygmund_bound(&mean.0, &second_moment.0, &theta))
        .map(PyExpr::from_expr)
        .map_err(tcs_error)
}

fn rationals(values: &Bound<'_, PyAny>) -> PyResult<Vec<BigRational>> {
    items(values)?.map(|value| rational(&value?)).collect()
}

fn rational_matrix(values: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<BigRational>>> {
    items(values)?.map(|row| rationals(&row?)).collect()
}

fn fractions(py: Python<'_>, values: &[BigRational]) -> PyResult<Vec<Py<PyAny>>> {
    values.iter().map(|value| fraction(py, value)).collect()
}

fn rationals_repr(values: &[BigRational]) -> String {
    values
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}

fn growth_power_repr(power: &native::GrowthPower) -> String {
    match power {
        native::GrowthPower::Rational(exponent) => format!("GrowthPower.rational({exponent})"),
        native::GrowthPower::Critical => "GrowthPower.critical()".to_owned(),
    }
}

fn log_factor_repr(factor: &native::LogFactor) -> String {
    match factor {
        native::LogFactor::Power(exponent) => format!("LogFactor.power({exponent})"),
        native::LogFactor::LogLog => "LogFactor.log_log()".to_owned(),
    }
}

fn critical_exponent_repr(exponent: &native::CriticalExponent) -> String {
    match exponent {
        native::CriticalExponent::Rational(exponent) => {
            format!("CriticalExponent.rational({exponent})")
        }
        native::CriticalExponent::Isolated { lower, upper } => {
            format!("CriticalExponent.isolated({lower}, {upper})")
        }
    }
}

fn theta_repr(theta: &native::ThetaBound) -> String {
    format!(
        "ThetaBound(power={}, log_factor={})",
        growth_power_repr(&theta.power),
        log_factor_repr(&theta.log_factor)
    )
}

fn tilt_repr(tilt: &native::ChernoffTilt) -> String {
    match tilt {
        native::ChernoffTilt::Finite(value) => format!("ChernoffTilt.finite({value})"),
        native::ChernoffTilt::NegativeInfinity => "ChernoffTilt.negative_infinity()".to_owned(),
        native::ChernoffTilt::PositiveInfinity => "ChernoffTilt.positive_infinity()".to_owned(),
    }
}

fn linear_program_error(error: LinearProgramError) -> PyErr {
    match error {
        LinearProgramError::ResourceLimit { .. } => PyOverflowError::new_err(error.to_string()),
        LinearProgramError::InvariantViolation(_) => PyRuntimeError::new_err(error.to_string()),
        _ => PyValueError::new_err(error.to_string()),
    }
}
fn rational_vector_details(label: &str, values: &[BigRational]) -> String {
    if values.is_empty() {
        return String::new();
    }
    let shown = values.len().min(PREVIEW_ROWS);
    let rows = values
        .iter()
        .take(shown)
        .enumerate()
        .map(|(index, value)| vec![index.to_string(), value.to_string()])
        .collect::<Vec<_>>();
    let summary = if shown == values.len() {
        format!("{label} ({shown} entries)")
    } else {
        format!("{label} (first {shown} of {} entries)", values.len())
    };
    html::details(&summary, &html::table(&["Index", "Value"], &rows))
}

fn boundedness_certificate_html(certificate: &NativeBoundednessCertificate) -> String {
    let mut out = html::card(
        "BoundednessCertificate",
        "Claimed dual upper bound on every feasible objective value",
        &[
            (
                "Objective upper bound",
                certificate.objective_upper_bound.to_string(),
            ),
            (
                "Dual multipliers",
                certificate.dual_multipliers.len().to_string(),
            ),
        ],
    );
    out.push_str(&rational_vector_details(
        "Dual multipliers",
        &certificate.dual_multipliers,
    ));
    out
}

fn optimality_certificate_html(certificate: &NativeOptimalityCertificate) -> String {
    let mut out = html::card(
        "OptimalityCertificate",
        "Claimed primal point and matching dual bound",
        &[
            ("Objective value", certificate.objective_value.to_string()),
            ("Primal variables", certificate.primal.len().to_string()),
            (
                "Objective upper bound",
                certificate.boundedness.objective_upper_bound.to_string(),
            ),
            (
                "Dual multipliers",
                certificate.boundedness.dual_multipliers.len().to_string(),
            ),
        ],
    );
    out.push_str(&rational_vector_details(
        "Primal solution",
        &certificate.primal,
    ));
    out.push_str(&rational_vector_details(
        "Dual multipliers",
        &certificate.boundedness.dual_multipliers,
    ));
    out
}

fn infeasibility_certificate_html(certificate: &NativeInfeasibilityCertificate) -> String {
    let mut out = html::card(
        "InfeasibilityCertificate",
        "Claimed Farkas multipliers",
        &[("Multipliers", certificate.multipliers.len().to_string())],
    );
    out.push_str(&rational_vector_details(
        "Farkas multipliers",
        &certificate.multipliers,
    ));
    out
}

fn unboundedness_certificate_html(certificate: &NativeUnboundednessCertificate) -> String {
    let mut out = html::card(
        "UnboundednessCertificate",
        "Claimed feasible point and improving recession direction",
        &[
            (
                "Initial objective",
                certificate.initial_objective.to_string(),
            ),
            (
                "Objective improvement per ray unit",
                certificate.objective_improvement.to_string(),
            ),
            (
                "Feasible point entries",
                certificate.feasible_point.len().to_string(),
            ),
            (
                "Improving ray entries",
                certificate.improving_ray.len().to_string(),
            ),
        ],
    );
    out.push_str(&rational_vector_details(
        "Feasible point",
        &certificate.feasible_point,
    ));
    out.push_str(&rational_vector_details(
        "Improving ray",
        &certificate.improving_ray,
    ));
    out
}

fn critical_exponent_text(exponent: &native::CriticalExponent) -> String {
    match exponent {
        native::CriticalExponent::Rational(value) => value.to_string(),
        native::CriticalExponent::Isolated { lower, upper } => {
            format!("{lower} < p < {upper}")
        }
    }
}

fn growth_power_text(power: &native::GrowthPower) -> String {
    match power {
        native::GrowthPower::Rational(value) => format!("x^({value})"),
        native::GrowthPower::Critical => "x^p".to_owned(),
    }
}

fn log_factor_text(factor: &native::LogFactor) -> String {
    match factor {
        native::LogFactor::Power(exponent) if exponent.is_zero() => String::new(),
        native::LogFactor::Power(exponent) if exponent.is_one() => "log(x)".to_owned(),
        native::LogFactor::Power(exponent) => format!("log(x)^({exponent})"),
        native::LogFactor::LogLog => "log(log(x))".to_owned(),
    }
}

fn theta_text(theta: &native::ThetaBound) -> String {
    let power = growth_power_text(&theta.power);
    let factor = log_factor_text(&theta.log_factor);
    if factor.is_empty() {
        format!("Θ({power})")
    } else {
        format!("Θ({power} · {factor})")
    }
}

fn chernoff_tilt_html(tilt: &native::ChernoffTilt) -> String {
    match tilt {
        native::ChernoffTilt::Finite(value) => inline_math(&latex(value)),
        native::ChernoffTilt::NegativeInfinity => "−∞".to_owned(),
        native::ChernoffTilt::PositiveInfinity => "+∞".to_owned(),
    }
}
