//! Exact differential-polynomial elimination and exterior differential systems.

use num_rational::BigRational;
use pyo3::exceptions::{PyOverflowError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use symrs::math::diffeq::diff_algebra::{
    self, CharacteristicSet, DiffAlgebraError, DiffAlgebraLimits, DifferentialComponent,
    DifferentialRing, Ranking,
    eds::{
        CartanReport, CartanVerdict, EdsError, EdsLimits, ExteriorDifferentialSystem, PolarSpace,
        PolynomialForm, models,
    },
};
use symrs::{Expr, GroebnerBasisError, Polynomial};

use crate::coerce::{Scalar, Variable, exprs, fraction, items, rational, symbols, wrap_exprs};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex};
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyDifferentialRing>()?;
    module.add_class::<PyCharacteristicSet>()?;
    module.add_class::<PyDifferentialComponent>()?;
    module.add_function(wrap_pyfunction!(characteristic_set, module)?)?;
    module.add_function(wrap_pyfunction!(decompose, module)?)?;
    module.add_class::<PyPolynomialForm>()?;
    module.add_class::<PyExteriorDifferentialSystem>()?;
    module.add_class::<PyPolarSpace>()?;
    module.add_class::<PyCartanReport>()
}

/// The ordered axes, dependent fields, and ranking of a differential polynomial ring.
#[pyclass(frozen, name = "DifferentialRing", module = "symrs.ode")]
struct PyDifferentialRing(DifferentialRing);

#[pymethods]
impl PyDifferentialRing {
    #[new]
    #[pyo3(signature = (axes, fields, *, ranking = "orderly"))]
    fn new(
        py: Python<'_>,
        axes: &Bound<'_, PyAny>,
        fields: &Bound<'_, PyAny>,
        ranking: &str,
    ) -> PyResult<Self> {
        let ranking = match ranking {
            "orderly" => Ranking::Orderly,
            "elimination" => Ranking::Elimination,
            _ => {
                return Err(PyValueError::new_err(
                    "ranking must be 'orderly' or 'elimination'",
                ));
            }
        };
        let axes = symbols(axes)?;
        let fields = symbols(fields)?;
        py.detach(|| DifferentialRing::new(axes, fields, ranking))
            .map(Self)
            .map_err(diff_error)
    }

    /// Obtain the jet coordinate for a field with one derivative count per axis.
    fn coordinate(&self, field: Variable, orders: Vec<usize>) -> PyResult<PyExpr> {
        self.0
            .coordinate(&field.0, &orders)
            .map(PyExpr::from_expr)
            .map_err(diff_error)
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Differential polynomial ring",
            "Exact rational jet coordinates",
            &[],
        )
    }
}

/// Compute an autoreduced differential chain without splitting singular loci.
/// Equations are exact differential polynomials set to zero.
#[pyfunction]
#[pyo3(signature = (ring, equations, *, max_steps = None, max_order = None))]
fn characteristic_set(
    py: Python<'_>,
    ring: &PyDifferentialRing,
    equations: &Bound<'_, PyAny>,
    max_steps: Option<usize>,
    max_order: Option<usize>,
) -> PyResult<PyCharacteristicSet> {
    let equations = exprs(equations)?;
    py.detach(|| {
        let equations = differential_polynomials(&ring.0, &equations)?;
        diff_algebra::characteristic_set(&ring.0, &equations, diff_limits(max_steps, max_order))
            .map(PyCharacteristicSet)
    })
    .map_err(diff_error)
}

/// Split a system into disjoint regular differential systems over differential fields.
/// Equations vanish, inequations are nonzero, and an empty list means inconsistency.
#[pyfunction]
#[pyo3(signature = (ring, equations, inequations = None, *, max_steps = None, max_order = None))]
fn decompose(
    py: Python<'_>,
    ring: &PyDifferentialRing,
    equations: &Bound<'_, PyAny>,
    inequations: Option<&Bound<'_, PyAny>>,
    max_steps: Option<usize>,
    max_order: Option<usize>,
) -> PyResult<Vec<PyDifferentialComponent>> {
    let equations = exprs(equations)?;
    let inequations = inequations.map(exprs).transpose()?.unwrap_or_default();
    py.detach(|| {
        let equations = differential_polynomials(&ring.0, &equations)?;
        let inequations = differential_polynomials(&ring.0, &inequations)?;
        diff_algebra::decompose(
            &ring.0,
            &equations,
            &inequations,
            diff_limits(max_steps, max_order),
        )
        .map(|components| {
            components
                .into_iter()
                .map(PyDifferentialComponent)
                .collect()
        })
    })
    .map_err(diff_error)
}

/// A differential chain whose saturated interpretation requires its nondegeneracy conditions.
#[pyclass(frozen, name = "CharacteristicSet", module = "symrs.ode")]
struct PyCharacteristicSet(CharacteristicSet);

#[pymethods]
impl PyCharacteristicSet {
    /// Exact chain equations in increasing rank order, or [1] for the unit chain.
    #[getter]
    fn equations(&self, py: Python<'_>) -> Vec<PyExpr> {
        py.detach(|| wrap_exprs(self.0.equations().map(Polynomial::to_expr)))
    }

    #[getter]
    fn is_unit(&self) -> bool {
        self.0.is_unit()
    }

    /// Initials and separants that must be nonzero, up to rational scaling.
    #[getter]
    fn non_degeneracy_conditions(&self, py: Python<'_>) -> Vec<PyExpr> {
        py.detach(|| {
            wrap_exprs(
                self.0
                    .non_degeneracy_conditions()
                    .iter()
                    .map(Polynomial::to_expr),
            )
        })
    }

    /// Pseudo-reduce by the chain and its prolongations, on the nondegenerate locus.
    #[pyo3(signature = (expression, *, max_steps = None, max_order = None))]
    fn reduce(
        &self,
        py: Python<'_>,
        expression: Scalar,
        max_steps: Option<usize>,
        max_order: Option<usize>,
    ) -> PyResult<PyExpr> {
        py.detach(|| {
            let polynomial = Polynomial::from_expr(&expression.0)?;
            let remainder = self
                .0
                .reduce(&polynomial, diff_limits(max_steps, max_order))?;
            Ok(PyExpr::from_expr(remainder.to_expr()))
        })
        .map_err(diff_error)
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Characteristic set",
            if self.0.is_unit() {
                "Unit chain"
            } else {
                "Differential autoreduced chain"
            },
            &[("Equations", self.0.equations().count().to_string())],
        )
    }
}

/// One regular component, with its differential chain and open conditions.
#[pyclass(frozen, name = "DifferentialComponent", module = "symrs.ode")]
struct PyDifferentialComponent(DifferentialComponent);

#[pymethods]
impl PyDifferentialComponent {
    #[getter]
    fn chain(&self, py: Python<'_>) -> PyCharacteristicSet {
        py.detach(|| PyCharacteristicSet(self.0.chain().clone()))
    }

    /// Exact polynomials required to be nonzero on this component.
    #[getter]
    fn inequations(&self, py: Python<'_>) -> Vec<PyExpr> {
        py.detach(|| wrap_exprs(self.0.inequations().iter().map(Polynomial::to_expr)))
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Differential component",
            "Regular system over differential fields",
            &[
                ("Equations", self.0.chain().equations().count().to_string()),
                ("Inequations", self.0.inequations().len().to_string()),
            ],
        )
    }
}

fn differential_polynomials(
    ring: &DifferentialRing,
    expressions: &[Expr],
) -> diff_algebra::Result<Vec<Polynomial>> {
    expressions
        .iter()
        .map(|expression| ring.polynomial(expression))
        .collect()
}

fn diff_limits(max_steps: Option<usize>, max_order: Option<usize>) -> DiffAlgebraLimits {
    let mut limits = DiffAlgebraLimits::default();
    if let Some(steps) = max_steps {
        limits = limits.with_max_steps(steps);
    }
    if let Some(order) = max_order {
        limits = limits.with_max_order(order);
    }
    limits
}

fn diff_error(error: DiffAlgebraError) -> PyErr {
    match error {
        DiffAlgebraError::StepLimit(_)
        | DiffAlgebraError::OrderLimit { .. }
        | DiffAlgebraError::Groebner(GroebnerBasisError::ResourceLimit { .. }) => {
            PyOverflowError::new_err(error.to_string())
        }
        DiffAlgebraError::Groebner(GroebnerBasisError::InvariantViolation(_)) => {
            PyRuntimeError::new_err(error.to_string())
        }
        _ => symrs_error(error),
    }
}

/// An exact homogeneous differential form with polynomial coefficients.
#[pyclass(frozen, name = "PolynomialForm", module = "symrs.ode")]
struct PyPolynomialForm(PolynomialForm);

#[pymethods]
impl PyPolynomialForm {
    /// Each term is an increasing tuple of zero-based wedge indices and a polynomial coefficient.
    #[new]
    fn new(py: Python<'_>, degree: usize, terms: Vec<(Vec<usize>, Scalar)>) -> PyResult<Self> {
        py.detach(|| PolynomialForm::new(degree, terms.into_iter().map(|(wedge, c)| (wedge, c.0))))
            .map(Self)
            .map_err(eds_error)
    }

    #[getter]
    fn degree(&self) -> usize {
        self.0.degree()
    }

    /// Nonzero terms in canonical wedge order.
    #[getter]
    fn terms(&self, py: Python<'_>) -> Vec<(Vec<usize>, PyExpr)> {
        py.detach(|| {
            self.0
                .coefficients()
                .map(|(wedge, coefficient)| {
                    (wedge.to_vec(), PyExpr::from_expr(coefficient.to_expr()))
                })
                .collect()
        })
    }

    fn _repr_latex_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let body = if self.0.is_zero() {
                "0".to_owned()
            } else {
                self.0
                    .coefficients()
                    .map(|(wedge, coefficient)| {
                        let coefficient = latex(&coefficient.to_expr());
                        if wedge.is_empty() {
                            coefficient
                        } else {
                            let factors = wedge
                                .iter()
                                .map(|index| format!(r"\mathrm{{d}}x_{{{index}}}"))
                                .collect::<Vec<_>>()
                                .join(r" \wedge ");
                            format!(r"\left({coefficient}\right){factors}")
                        }
                    })
                    .collect::<Vec<_>>()
                    .join(" + ")
            };
            inline_math(&body)
        })
    }
}

/// A differential ideal generated by polynomial forms and their exterior derivatives.
#[pyclass(frozen, name = "ExteriorDifferentialSystem", module = "symrs.ode")]
struct PyExteriorDifferentialSystem(ExteriorDifferentialSystem);

#[pymethods]
impl PyExteriorDifferentialSystem {
    #[new]
    fn new(
        py: Python<'_>,
        coordinates: &Bound<'_, PyAny>,
        generators: Vec<Py<PyPolynomialForm>>,
    ) -> PyResult<Self> {
        let coordinates = symbols(coordinates)?;
        py.detach(|| {
            let generators = generators.iter().map(|form| form.get().0.clone()).collect();
            ExteriorDifferentialSystem::new(coordinates, generators)
        })
        .map(Self)
        .map_err(eds_error)
    }

    /// The Cauchy–Riemann equations on (x, y, u, v).
    #[staticmethod]
    fn cauchy_riemann(py: Python<'_>) -> PyResult<Self> {
        py.detach(models::cauchy_riemann)
            .map(Self)
            .map_err(eds_error)
    }

    /// Contact system for u_t = u_xx on (x, t, u, p, q).
    #[staticmethod]
    fn heat(py: Python<'_>) -> PyResult<Self> {
        py.detach(models::heat).map(Self).map_err(eds_error)
    }

    /// Contact system for u_tt = u_xx on (x, t, u, p, q).
    #[staticmethod]
    fn wave(py: Python<'_>) -> PyResult<Self> {
        py.detach(models::wave).map(Self).map_err(eds_error)
    }

    /// The system dz - x dx = 0 on (x, y, z).
    #[staticmethod]
    fn frobenius(py: Python<'_>) -> PyResult<Self> {
        py.detach(models::frobenius).map(Self).map_err(eds_error)
    }

    #[getter]
    fn coordinates(&self) -> Vec<PyExpr> {
        wrap_exprs(self.0.coordinates().iter().cloned().map(Expr::symbol))
    }

    /// The generators including their nonzero exterior derivatives.
    #[getter]
    fn generators(&self, py: Python<'_>) -> Vec<PyPolynomialForm> {
        py.detach(|| {
            self.0
                .generators()
                .iter()
                .cloned()
                .map(PyPolynomialForm)
                .collect()
        })
    }

    /// The exact polar space for the given rational point and ordered flag basis.
    #[pyo3(signature = (point, flag, *, max_work = None))]
    fn polar_space(
        &self,
        py: Python<'_>,
        point: &Bound<'_, PyAny>,
        flag: &Bound<'_, PyAny>,
        max_work: Option<usize>,
    ) -> PyResult<PyPolarSpace> {
        let point = rational_vector(point)?;
        let flag = rational_flag(flag)?;
        py.detach(|| self.0.polar_space(&point, &flag, eds_limits(max_work)))
            .map(PyPolarSpace)
            .map_err(eds_error)
    }

    /// Test a rational integral flag with a chart specified by zero-based coordinate indices.
    #[pyo3(signature = (point, flag, independence, *, max_work = None))]
    fn cartan_test(
        &self,
        py: Python<'_>,
        point: &Bound<'_, PyAny>,
        flag: &Bound<'_, PyAny>,
        independence: Vec<usize>,
        max_work: Option<usize>,
    ) -> PyResult<PyCartanReport> {
        let point = rational_vector(point)?;
        let flag = rational_flag(flag)?;
        py.detach(|| {
            self.0
                .cartan_test(&point, &flag, &independence, eds_limits(max_work))
        })
        .map(PyCartanReport)
        .map_err(eds_error)
    }

    fn _repr_html_(&self) -> String {
        let coordinates = self
            .0
            .coordinates()
            .iter()
            .map(|s| s.name())
            .collect::<Vec<_>>();
        html::card(
            "Exterior differential system",
            "Polynomial differential ideal",
            &[
                ("Ambient coordinates", coordinates.join(", ")),
                ("Closed generators", self.0.generators().len().to_string()),
            ],
        )
    }
}

/// A polar space at a rational integral element.
#[pyclass(frozen, name = "PolarSpace", module = "symrs.ode")]
struct PyPolarSpace(PolarSpace);

#[pymethods]
impl PyPolarSpace {
    #[getter]
    fn codimension(&self) -> usize {
        self.0.codimension
    }

    /// A rational basis in ambient coordinate order.
    #[getter]
    fn basis(&self, py: Python<'_>) -> PyResult<Vec<Vec<Py<PyAny>>>> {
        self.0
            .basis
            .iter()
            .map(|vector| vector.iter().map(|value| fraction(py, value)).collect())
            .collect()
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Polar space",
            "Exact rational tangent basis",
            &[
                ("Codimension", self.0.codimension.to_string()),
                ("Basis vectors", self.0.basis.len().to_string()),
            ],
        )
    }
}

/// Cartan test results for a particular flag, not a global property of the system.
#[pyclass(frozen, name = "CartanReport", module = "symrs.ode")]
struct PyCartanReport(CartanReport);

#[pymethods]
impl PyCartanReport {
    #[getter]
    fn polar_codimensions(&self) -> Vec<usize> {
        self.0.polar_codimensions.clone()
    }

    #[getter]
    fn characters(&self) -> Vec<usize> {
        self.0.characters.clone()
    }

    #[getter]
    fn cartan_bound(&self) -> usize {
        self.0.cartan_bound
    }

    /// None when local smoothness and codimension could not be certified.
    #[getter]
    fn codimension(&self) -> Option<usize> {
        self.0.codimension
    }

    #[getter]
    fn verdict(&self) -> &'static str {
        match self.0.verdict {
            CartanVerdict::Ordinary => "ordinary",
            CartanVerdict::Deficient => "deficient",
            CartanVerdict::UnsupportedNonlinearIntegralLocus => {
                "unsupported_nonlinear_integral_locus"
            }
            CartanVerdict::UnsupportedIntegralLocusRank => "unsupported_integral_locus_rank",
        }
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Cartan test",
            self.verdict(),
            &[
                ("Characters", format!("{:?}", self.0.characters)),
                ("Cartan bound", self.0.cartan_bound.to_string()),
                (
                    "Codimension",
                    self.0
                        .codimension
                        .map_or_else(|| "Not certified".to_owned(), |d| d.to_string()),
                ),
            ],
        )
    }
}

fn rational_vector(values: &Bound<'_, PyAny>) -> PyResult<Vec<BigRational>> {
    items(values)?.map(|value| rational(&value?)).collect()
}

fn rational_flag(values: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<BigRational>>> {
    items(values)?
        .map(|value| rational_vector(&value?))
        .collect()
}

fn eds_limits(max_work: Option<usize>) -> EdsLimits {
    let limits = EdsLimits::default();
    match max_work {
        Some(work) => limits.with_max_work(work),
        None => limits,
    }
}

fn eds_error(error: EdsError) -> PyErr {
    match error {
        EdsError::WorkLimit(_) => PyOverflowError::new_err(error.to_string()),
        _ => symrs_error(error),
    }
}
