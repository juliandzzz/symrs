//! Rational ODE analysis, differential elimination, and measurement design.

use num_bigint::BigInt;
use pyo3::prelude::*;
use symrs::math::diffeq::diff_algebra::{DiffAlgebraError, DiffAlgebraLimits};
use symrs::{Polynomial, RationalFunction, RationalFunctionError, Symbol};
use symrs_bio::pharmacology::identifiability::{
    GlobalAnalysis, GlobalIdentifiability, IdentifiabilityLimits, InputOutputCharacteristicSet,
    LocalAnalysis, LocalIdentifiability, MeasurementGoal, RationalOde,
};

use crate::coerce::{Scalar, Variable, variables, wrap_exprs};
use crate::core::PyExpr;
use crate::core::latex::{bmatrix, inline_math, latex};
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyRationalOde>()?;
    module.add_class::<PyIdentifiabilityLimits>()?;
    module.add_class::<PyMeasurementGoal>()?;
    module.add_class::<PyLocalAnalysis>()?;
    module.add_class::<PyGlobalAnalysis>()?;
    module.add_class::<PyInputOutputCharacteristicSet>()
}

/// Rational dynamics with named states, constant unknown parameters, and free known inputs.
#[pyclass(frozen, name = "RationalOde", module = "symrs.bio.pharmacology")]
struct PyRationalOde(RationalOde);

#[pymethods]
impl PyRationalOde {
    #[new]
    fn new(
        py: Python<'_>,
        time: Variable,
        dynamics: Vec<(Variable, Scalar)>,
        parameters: Vec<Variable>,
        inputs: Vec<Variable>,
        readouts: Vec<(Variable, Scalar)>,
    ) -> PyResult<Self> {
        py.detach(|| {
            RationalOde::new(
                time.0,
                rational_pairs(dynamics)?,
                variables(parameters),
                variables(inputs),
                rational_pairs(readouts)?,
            )
            .map(Self)
        })
        .map_err(symrs_error)
    }

    /// Compute exact generic local rank and per-parameter identifiability.
    #[pyo3(signature = (*, limits = None))]
    fn analyze_local(
        &self,
        py: Python<'_>,
        limits: Option<&PyIdentifiabilityLimits>,
    ) -> PyResult<PyLocalAnalysis> {
        py.detach(|| self.0.analyze_local(native_limits(limits)))
            .map(PyLocalAnalysis)
            .map_err(symrs_error)
    }

    /// Compute each parameter's generic degree over the output differential field.
    #[pyo3(signature = (*, limits = None))]
    fn analyze_global(
        &self,
        py: Python<'_>,
        limits: Option<&PyIdentifiabilityLimits>,
    ) -> PyResult<PyGlobalAnalysis> {
        py.detach(|| self.0.analyze_global(native_limits(limits)))
            .map(PyGlobalAnalysis)
            .map_err(symrs_error)
    }

    /// Return the generic degree of a rational parameter combination, or None if unidentifiable.
    #[pyo3(signature = (combination, *, limits = None))]
    fn analyze_combination(
        &self,
        py: Python<'_>,
        combination: Scalar,
        limits: Option<&PyIdentifiabilityLimits>,
    ) -> PyResult<Option<u32>> {
        py.detach(|| {
            let combination = RationalFunction::from_expr_algebraic(&combination.0)?;
            self.0
                .analyze_combination(&combination, native_limits(limits))
        })
        .map(global_degree)
        .map_err(symrs_error)
    }

    /// Eliminate hidden states on the generic locus of the rational ODE.
    #[pyo3(signature = (*, limits = None))]
    fn input_output_characteristic_set(
        &self,
        py: Python<'_>,
        limits: Option<&PyIdentifiabilityLimits>,
    ) -> PyResult<PyInputOutputCharacteristicSet> {
        py.detach(|| {
            self.0
                .input_output_characteristic_set(native_limits(limits))
        })
        .map(PyInputOutputCharacteristicSet)
        .map_err(symrs_error)
    }

    /// Find a smallest successful subset of ordered candidate state names, or None.
    #[pyo3(signature = (candidates, goal, *, limits = None))]
    fn minimal_state_measurements(
        &self,
        py: Python<'_>,
        candidates: Vec<Variable>,
        goal: PyMeasurementGoal,
        limits: Option<&PyIdentifiabilityLimits>,
    ) -> PyResult<Option<Vec<String>>> {
        py.detach(|| {
            let goal = match goal {
                PyMeasurementGoal::Parameters => MeasurementGoal::Parameters,
                PyMeasurementGoal::AugmentedState => MeasurementGoal::AugmentedState,
            };
            self.0
                .minimal_state_measurements(&variables(candidates), goal, native_limits(limits))
                .map(|subset| {
                    subset.map(|names| names.iter().map(|name| name.name().to_owned()).collect())
                })
        })
        .map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        html::card("Rational ODE", "Free initial states and known inputs", &[])
    }
}

/// Resource limits for generic structural identifiability analyses.
#[pyclass(
    frozen,
    name = "IdentifiabilityLimits",
    module = "symrs.bio.pharmacology"
)]
struct PyIdentifiabilityLimits(IdentifiabilityLimits);

#[pymethods]
impl PyIdentifiabilityLimits {
    #[new]
    #[pyo3(signature = (*, max_jet_order = None, max_polynomial_terms = None, max_symbolic_work = None, max_measurement_subsets = None))]
    fn new(
        max_jet_order: Option<usize>,
        max_polynomial_terms: Option<usize>,
        max_symbolic_work: Option<usize>,
        max_measurement_subsets: Option<usize>,
    ) -> Self {
        let mut limits = IdentifiabilityLimits::default();
        if let Some(value) = max_jet_order {
            limits = limits.with_max_jet_order(value);
        }
        if let Some(value) = max_polynomial_terms {
            limits = limits.with_max_polynomial_terms(value);
        }
        if let Some(value) = max_symbolic_work {
            limits = limits.with_max_symbolic_work(value);
        }
        if let Some(value) = max_measurement_subsets {
            limits = limits.with_max_measurement_subsets(value);
        }
        Self(limits)
    }
}

/// Identify all parameters only, or all parameters and free initial states.
#[pyclass(
    eq,
    frozen,
    from_py_object,
    name = "MeasurementGoal",
    module = "symrs.bio.pharmacology"
)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum PyMeasurementGoal {
    Parameters,
    AugmentedState,
}

/// Generic local rank and per-parameter finite-ambiguity classifications.
#[pyclass(frozen, name = "LocalAnalysis", module = "symrs.bio.pharmacology")]
struct PyLocalAnalysis(LocalAnalysis);

#[pymethods]
impl PyLocalAnalysis {
    #[getter]
    fn augmented_rank(&self) -> usize {
        self.0.augmented_rank()
    }

    #[getter]
    fn augmented_dimension(&self) -> usize {
        self.0.augmented_dimension()
    }

    #[getter]
    fn jet_order(&self) -> usize {
        self.0.jet_order()
    }

    /// Return (name, locally identifiable) pairs in parameter order.
    #[getter]
    fn parameters(&self) -> Vec<(String, bool)> {
        self.0
            .parameters()
            .iter()
            .map(|(name, class)| {
                (
                    name.name().to_owned(),
                    *class == LocalIdentifiability::LocallyIdentifiable,
                )
            })
            .collect()
    }

    /// Decide whether a rational combination has only finitely many generic values.
    #[pyo3(signature = (combination, *, limits = None))]
    fn identifies_combination(
        &self,
        py: Python<'_>,
        combination: Scalar,
        limits: Option<&PyIdentifiabilityLimits>,
    ) -> PyResult<bool> {
        py.detach(|| {
            let combination = RationalFunction::from_expr_algebraic(&combination.0)?;
            self.0
                .identifies_combination(&combination, native_limits(limits))
        })
        .map_err(symrs_error)
    }

    /// Return a rational vector-space basis of identifiable Laurent exponent directions.
    #[pyo3(signature = (*, limits = None))]
    fn laurent_monomial_exponents(
        &self,
        py: Python<'_>,
        limits: Option<&PyIdentifiabilityLimits>,
    ) -> PyResult<Vec<Vec<BigInt>>> {
        py.detach(|| self.0.laurent_monomial_exponents(native_limits(limits)))
            .map_err(symrs_error)
    }

    fn _repr_html_(&self) -> String {
        let summary = format!(
            "Augmented rank {}/{} at jet order {}",
            self.augmented_rank(),
            self.augmented_dimension(),
            self.jet_order()
        );
        let rows: Vec<_> = self
            .0
            .parameters()
            .iter()
            .map(|(name, class)| {
                let status = match class {
                    LocalIdentifiability::LocallyIdentifiable => "Locally identifiable",
                    LocalIdentifiability::Unidentifiable => "Unidentifiable",
                };
                (name.name(), status.to_owned())
            })
            .collect();
        html::card("Local identifiability", &summary, &rows)
    }
}

/// Each parameter's generic degree, with a separate local rank report.
#[pyclass(frozen, name = "GlobalAnalysis", module = "symrs.bio.pharmacology")]
struct PyGlobalAnalysis(GlobalAnalysis);

#[pymethods]
impl PyGlobalAnalysis {
    #[getter]
    fn local(&self, py: Python<'_>) -> PyLocalAnalysis {
        py.detach(|| PyLocalAnalysis(self.0.local().clone()))
    }

    /// Return (name, degree) pairs in parameter order; None means unidentifiable.
    #[getter]
    fn parameters(&self) -> Vec<(String, Option<u32>)> {
        self.0
            .parameters()
            .iter()
            .map(|(name, class)| (name.name().to_owned(), global_degree(*class)))
            .collect()
    }

    fn _repr_html_(&self) -> String {
        let rows: Vec<_> = self
            .0
            .parameters()
            .iter()
            .map(|(name, class)| {
                let status = match class {
                    GlobalIdentifiability::GloballyIdentifiable => "Globally identifiable".into(),
                    GlobalIdentifiability::LocallyButNotGloballyIdentifiable { degree } => {
                        format!("Finite ambiguity (degree {degree})")
                    }
                    GlobalIdentifiability::Unidentifiable => "Unidentifiable".into(),
                };
                (name.name(), status)
            })
            .collect();
        html::card("Global identifiability", "Generic complex fibers", &rows)
    }
}

/// Input-output equations and their differential chain on the generic regular locus.
#[pyclass(
    frozen,
    name = "InputOutputCharacteristicSet",
    module = "symrs.bio.pharmacology"
)]
struct PyInputOutputCharacteristicSet(InputOutputCharacteristicSet);

#[pymethods]
impl PyInputOutputCharacteristicSet {
    /// Return only the equations with output leaders.
    #[getter]
    fn equations(&self, py: Python<'_>) -> Vec<PyExpr> {
        py.detach(|| wrap_exprs(self.0.equations().iter().map(Polynomial::to_expr)))
    }

    /// Return the normalized source denominators that were localized.
    #[getter]
    fn source_denominators(&self, py: Python<'_>) -> Vec<PyExpr> {
        py.detach(|| wrap_exprs(self.0.source_denominators().iter().map(Polynomial::to_expr)))
    }

    /// Return the full chain, including state equations and denominator localizations.
    #[getter]
    fn chain_equations(&self, py: Python<'_>) -> Vec<PyExpr> {
        py.detach(|| wrap_exprs(self.0.chain().equations().map(Polynomial::to_expr)))
    }

    /// Return the initials and separants required to be nonzero.
    #[getter]
    fn non_degeneracy_conditions(&self, py: Python<'_>) -> Vec<PyExpr> {
        py.detach(|| {
            wrap_exprs(
                self.0
                    .chain()
                    .non_degeneracy_conditions()
                    .iter()
                    .map(Polynomial::to_expr),
            )
        })
    }

    /// Obtain the named jet coordinate for a field differentiated in model time.
    fn coordinate(&self, field: Variable, order: usize) -> PyResult<PyExpr> {
        self.0
            .ring()
            .coordinate(&field.0, &[order])
            .map(PyExpr::from_expr)
            .map_err(symrs_error)
    }

    /// Pseudo-reduce a differential polynomial on the chain's regular locus.
    fn reduce(&self, py: Python<'_>, expression: Scalar) -> PyResult<PyExpr> {
        py.detach(|| {
            let polynomial = Polynomial::from_expr(&expression.0)?;
            let remainder = self
                .0
                .chain()
                .reduce(&polynomial, DiffAlgebraLimits::default())?;
            Ok::<_, DiffAlgebraError>(PyExpr::from_expr(remainder.to_expr()))
        })
        .map_err(symrs_error)
    }

    fn _repr_latex_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            inline_math(&bmatrix(
                self.0
                    .equations()
                    .iter()
                    .map(|equation| [format!("{} = 0", latex(&equation.to_expr()))]),
            ))
        })
    }
}

fn rational_pairs(
    pairs: Vec<(Variable, Scalar)>,
) -> Result<Vec<(Symbol, RationalFunction)>, RationalFunctionError> {
    pairs
        .into_iter()
        .map(|(name, expression)| {
            RationalFunction::from_expr_algebraic(&expression.0).map(|value| (name.0, value))
        })
        .collect()
}

fn native_limits(limits: Option<&PyIdentifiabilityLimits>) -> IdentifiabilityLimits {
    limits.map(|limits| limits.0).unwrap_or_default()
}

fn global_degree(class: GlobalIdentifiability) -> Option<u32> {
    match class {
        GlobalIdentifiability::GloballyIdentifiable => Some(1),
        GlobalIdentifiability::LocallyButNotGloballyIdentifiable { degree } => Some(degree),
        GlobalIdentifiability::Unidentifiable => None,
    }
}
