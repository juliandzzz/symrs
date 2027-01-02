//! Covariant derivatives, exact connections, and scalar integration by parts.

use pyo3::prelude::*;
use symrs::Expr;
use symrs_tensor::{
    CovariantConnection, CovariantDerivative, CovariantExpr, CovariantFactor, CovariantTerm,
    TensorMetric,
};

use crate::coerce as exact;
use crate::core::latex::inline_math;
use crate::display::html;
use crate::support::symrs_error;

use super::{
    PyGrading, PyIndex, PyTensorFactor, PyTensorHead, PyTensorMetric, PyTensorProduct, PyTensorSum,
    coefficient_object, condition_strings, extract_grading, factor_latex, indexed_latex,
    positive_dimension, sum_latex, tensor_limits,
};

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyCovariantDerivative>()?;
    module.add_class::<PyCovariantFactor>()?;
    module.add_class::<PyCovariantTerm>()?;
    module.add_class::<PyCovariantExpr>()?;
    module.add_class::<PyCovariantConnection>()
}

fn derivative_latex(derivative: &CovariantDerivative) -> String {
    indexed_latex(r"\nabla", std::slice::from_ref(derivative.index()))
}

fn covariant_factor_latex(factor: &CovariantFactor) -> String {
    let mut body = factor
        .derivatives()
        .map(|derivative| derivative_latex(&derivative))
        .collect::<Vec<_>>();
    body.push(factor_latex(&factor.tensor()));
    body.join(r"\,")
}

fn covariant_term_latex(term: &CovariantTerm) -> String {
    term.factors()
        .map(|factor| covariant_factor_latex(&factor))
        .collect::<Vec<_>>()
        .join(r"\,")
}

/// An indexed covariant derivative with explicit parity.
#[pyclass(
    frozen,
    eq,
    from_py_object,
    name = "CovariantDerivative",
    module = "symrs.tensor"
)]
#[derive(Clone, PartialEq, Eq)]
struct PyCovariantDerivative(CovariantDerivative);

#[pymethods]
impl PyCovariantDerivative {
    fn _repr_latex_(&self) -> String {
        inline_math(&derivative_latex(&self.0))
    }

    #[new]
    #[pyo3(signature = (index, *, grading=None))]
    fn new(index: PyIndex, grading: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let derivative = CovariantDerivative::new(index.0);
        let derivative = match grading {
            Some(value) => derivative.with_grading(extract_grading(value)?),
            None => derivative,
        };
        Ok(Self(derivative))
    }

    /// The index occurrence of this derivative.
    #[getter]
    fn index(&self) -> PyIndex {
        PyIndex(self.0.index().clone())
    }

    /// The parity used in the graded Leibniz rule.
    #[getter]
    fn grading(&self) -> PyGrading {
        self.0.grading().into()
    }
}

/// An indexed tensor occurrence with an ordered derivative prefix.
#[pyclass(
    frozen,
    eq,
    from_py_object,
    name = "CovariantFactor",
    module = "symrs.tensor"
)]
#[derive(Clone, PartialEq, Eq)]
struct PyCovariantFactor(CovariantFactor);

#[pymethods]
impl PyCovariantFactor {
    fn _repr_latex_(&self) -> String {
        inline_math(&covariant_factor_latex(&self.0))
    }

    #[new]
    #[pyo3(signature = (tensor, derivatives=None))]
    fn new(tensor: &PyTensorFactor, derivatives: Option<Vec<PyCovariantDerivative>>) -> Self {
        Self(CovariantFactor::new(
            tensor.0.clone(),
            derivatives
                .unwrap_or_default()
                .into_iter()
                .map(|derivative| derivative.0)
                .collect(),
        ))
    }

    /// The undifferentiated tensor occurrence.
    #[getter]
    fn tensor(&self) -> PyTensorFactor {
        PyTensorFactor(self.0.tensor())
    }

    /// The derivatives in outermost-first order.
    #[getter]
    fn derivatives(&self) -> Vec<PyCovariantDerivative> {
        self.0.derivatives().map(PyCovariantDerivative).collect()
    }

    /// The combined parity of the tensor and its derivative prefix.
    #[getter]
    fn grading(&self) -> PyGrading {
        self.0.grading().into()
    }
}

/// A product of possibly differentiated factors with Einstein contractions.
#[pyclass(
    frozen,
    eq,
    from_py_object,
    name = "CovariantTerm",
    module = "symrs.tensor"
)]
#[derive(Clone, PartialEq, Eq)]
struct PyCovariantTerm(CovariantTerm);

#[pymethods]
impl PyCovariantTerm {
    fn _repr_latex_(&self) -> String {
        let body = covariant_term_latex(&self.0);
        inline_math(if body.is_empty() { "1" } else { &body })
    }

    #[new]
    fn new(py: Python<'_>, factors: Vec<PyCovariantFactor>) -> PyResult<Self> {
        py.detach(|| CovariantTerm::new(factors.into_iter().map(|factor| factor.0).collect()))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Lift an undifferentiated tensor product into a covariant term.
    #[staticmethod]
    fn from_tensor_product(product: &PyTensorProduct) -> Self {
        Self(CovariantTerm::from(product.0.clone()))
    }

    /// The factors in their current product order.
    #[getter]
    fn factors(&self) -> Vec<PyCovariantFactor> {
        self.0.factors().map(PyCovariantFactor).collect()
    }

    /// The free tensor and derivative indices in name order.
    #[getter]
    fn free_indices(&self) -> Vec<PyIndex> {
        self.0.free_indices().into_iter().map(PyIndex).collect()
    }
}

/// An exact combination of covariant terms with constant coefficients and a common free signature.
#[pyclass(frozen, eq, name = "CovariantExpr", module = "symrs.tensor")]
#[derive(PartialEq, Eq)]
struct PyCovariantExpr(CovariantExpr<Expr>);

#[pymethods]
impl PyCovariantExpr {
    fn _repr_latex_(&self) -> String {
        inline_math(&sum_latex(self.0.terms().map(|(coefficient, term)| {
            (coefficient, covariant_term_latex(&term))
        })))
    }

    #[new]
    fn new(py: Python<'_>, terms: &Bound<'_, PyAny>) -> PyResult<Self> {
        let terms = exact::items(terms)?
            .map(|term| {
                let (value, term): (Bound<'_, PyAny>, PyCovariantTerm) = term?.extract()?;
                Ok((exact::expr(&value)?, term.0))
            })
            .collect::<PyResult<Vec<_>>>()?;
        py.detach(|| CovariantExpr::new(terms))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Lift an ordinary tensor sum into the covariant representation.
    #[staticmethod]
    fn from_tensor_sum(sum: &PyTensorSum) -> Self {
        Self(CovariantExpr::from(sum.0.clone()))
    }

    /// Terms as (fractions.Fraction or Expr, CovariantTerm) pairs.
    #[getter]
    fn terms(&self, py: Python<'_>) -> PyResult<Vec<(Py<PyAny>, PyCovariantTerm)>> {
        self.0
            .terms()
            .map(|(value, term)| Ok((coefficient_object(py, value)?, PyCovariantTerm(term))))
            .collect()
    }

    /// Domain restrictions on all coefficients, including cancelled terms.
    #[getter]
    fn conditions(&self) -> Vec<String> {
        condition_strings(self.0.domain_conditions())
    }

    /// The common free index signature, also retained on zero expressions.
    #[getter]
    fn free_indices(&self) -> Vec<PyIndex> {
        self.0.free_indices().iter().cloned().map(PyIndex).collect()
    }

    /// Test whether there are no nonzero terms.
    fn is_zero(&self) -> bool {
        self.0.is_zero()
    }

    /// Apply the graded Leibniz rule, treating metrics, identities and alternating even
    /// volume tensors named eps, epsilon, ε or ϵ as covariantly constant.
    fn differentiate(&self, py: Python<'_>, derivative: &PyCovariantDerivative) -> PyResult<Self> {
        let derivative = derivative.0.clone();
        py.detach(|| self.0.differentiate(derivative))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Reduce slot identities while retaining a basis drawn from the input terms.
    #[pyo3(signature = (*, dimension=None, max_monomial_size=None, max_orbit_steps=None, max_relation_steps=None))]
    fn meld(
        &self,
        py: Python<'_>,
        dimension: Option<usize>,
        max_monomial_size: Option<usize>,
        max_orbit_steps: Option<usize>,
        max_relation_steps: Option<usize>,
    ) -> PyResult<Self> {
        let limits = tensor_limits(max_monomial_size, max_orbit_steps, max_relation_steps);
        let reducer =
            symrs_tensor::TensorCanonicalizer::new(positive_dimension(dimension)?, limits);
        py.detach(|| self.0.meld(&reducer))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Apply tensor slot identities and optional Schouten relations without commuting derivatives.
    #[pyo3(signature = (*, dimension=None))]
    fn canonicalize(&self, py: Python<'_>, dimension: Option<usize>) -> PyResult<Self> {
        let dimension = positive_dimension(dimension)?;
        py.detach(|| match dimension {
            Some(dimension) => self.0.canonicalize_in_dimension(dimension),
            None => self.0.canonicalize(),
        })
        .map(Self)
        .map_err(symrs_error)
    }
}

#[derive(FromPyObject)]
enum MetricInput {
    Metric(PyTensorMetric),
    Name(String),
}

impl MetricInput {
    fn into_metric(self) -> TensorMetric {
        match self {
            Self::Metric(metric) => metric.0,
            Self::Name(name) => TensorMetric::new(name),
        }
    }
}

/// A metric-compatible connection with curvature and optional torsion.
#[pyclass(frozen, eq, name = "CovariantConnection", module = "symrs.tensor")]
#[derive(Clone, PartialEq, Eq)]
struct PyCovariantConnection(CovariantConnection);

#[pymethods]
impl PyCovariantConnection {
    fn _repr_html_(&self) -> String {
        let torsion = self.0.torsion();
        html::card(
            "Covariant connection",
            if torsion.is_some() {
                "With torsion"
            } else {
                "Torsion-free"
            },
            &[
                ("Metric", self.0.metric().name().to_owned()),
                ("Curvature", self.0.curvature().name().to_owned()),
                (
                    "Torsion",
                    torsion.map_or_else(|| "None".to_owned(), |head| head.name().to_owned()),
                ),
            ],
        )
    }

    /// Declare the torsion-free Levi-Civita connection.
    #[staticmethod]
    #[pyo3(signature = (metric, curvature, *, max_monomial_size=None, max_orbit_steps=None, max_relation_steps=None))]
    fn torsion_free(
        metric: MetricInput,
        curvature: String,
        max_monomial_size: Option<usize>,
        max_orbit_steps: Option<usize>,
        max_relation_steps: Option<usize>,
    ) -> Self {
        let limits = tensor_limits(max_monomial_size, max_orbit_steps, max_relation_steps);
        Self(CovariantConnection::torsion_free(metric.into_metric(), curvature).with_limits(limits))
    }

    /// Declare a metric-compatible connection with torsion T^e_ab.
    #[staticmethod]
    #[pyo3(signature = (metric, curvature, torsion, *, max_monomial_size=None, max_orbit_steps=None, max_relation_steps=None))]
    fn torsionful(
        metric: MetricInput,
        curvature: String,
        torsion: String,
        max_monomial_size: Option<usize>,
        max_orbit_steps: Option<usize>,
        max_relation_steps: Option<usize>,
    ) -> Self {
        let limits = tensor_limits(max_monomial_size, max_orbit_steps, max_relation_steps);
        Self(
            CovariantConnection::torsionful(metric.into_metric(), curvature, torsion)
                .with_limits(limits),
        )
    }

    /// The metric used for raising derivative and curvature slots.
    #[getter]
    fn metric(&self) -> PyTensorMetric {
        PyTensorMetric(self.0.metric().clone())
    }

    /// The all-lowered curvature head R_abcd.
    #[getter]
    fn curvature(&self) -> PyTensorHead {
        PyTensorHead(self.0.curvature().clone())
    }

    /// The torsion head T^e_ab, if this connection has torsion.
    #[getter]
    fn torsion(&self) -> Option<PyTensorHead> {
        self.0.torsion().cloned().map(PyTensorHead)
    }

    /// Expand [∇_a, ∇_b] on an expression in curvature and torsion.
    #[pyo3(signature = (a, b, expression))]
    fn commutator(
        &self,
        py: Python<'_>,
        a: PyIndex,
        b: PyIndex,
        expression: &PyCovariantExpr,
    ) -> PyResult<PyCovariantExpr> {
        py.detach(|| self.0.commutator(a.0, b.0, &expression.0))
            .map(PyCovariantExpr)
            .map_err(symrs_error)
    }

    /// Lower raised even derivatives and reduce Ricci and differential Bianchi identities.
    /// A matching TensorHead.riemann is connection curvature only for a torsion-free connection.
    fn sort_derivatives(
        &self,
        py: Python<'_>,
        expression: &PyCovariantExpr,
    ) -> PyResult<PyCovariantExpr> {
        py.detach(|| self.0.sort_derivatives(&expression.0))
            .map(PyCovariantExpr)
            .map_err(symrs_error)
    }

    /// Integrate the outer derivative off one selected factor of a scalar expression.
    #[pyo3(signature = (expression, term, factor))]
    fn integrate_by_parts(
        &self,
        py: Python<'_>,
        expression: &PyCovariantExpr,
        term: usize,
        factor: usize,
    ) -> PyResult<PyCovariantExpr> {
        py.detach(|| self.0.integrate_by_parts(&expression.0, term, factor))
            .map(PyCovariantExpr)
            .map_err(symrs_error)
    }

    /// Reduce a scalar expression modulo IBP, even derivative commutators, and tensor identities.
    fn normalize_ibp(
        &self,
        py: Python<'_>,
        expression: &PyCovariantExpr,
    ) -> PyResult<PyCovariantExpr> {
        py.detach(|| self.0.normalize_ibp(&expression.0))
            .map(PyCovariantExpr)
            .map_err(symrs_error)
    }
}
