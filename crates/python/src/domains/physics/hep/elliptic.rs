//! Exact elliptic cut periods and local solutions of their Picard–Fuchs equations.

use num_rational::BigRational;
use num_traits::{One, Zero};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use symrs::math::structures::algebraic_field::AlgebraicScalar;
use symrs::{Expr, RationalFunction};
use symrs_algebra::AlgExtElem;
use symrs_hep::flow::elliptic::{
    EqualMassSunrise, FrobeniusBasis, FrobeniusLimits, FrobeniusSeries, Local, LocalBasis,
    LocalSeries, PicardFuchsOperator, QuarticPeriods, RegulatedFrobeniusSeries, SunriseSingularity,
    UnequalMassSunrise,
};

use crate::coerce::{Scalar, Variable, fraction, fractions, rational};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex, rational_latex, symbol_latex};
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyPicardFuchsOperator>()?;
    module.add_class::<PyQuarticPeriods>()?;
    module.add_class::<PyEqualMassSunrise>()?;
    module.add_class::<PyUnequalMassSunrise>()?;
    module.add_class::<PyFrobeniusBasis>()?;
    module.add_class::<PyFrobeniusSeries>()?;
    module.add_class::<PyRegulatedFrobeniusSeries>()
}

/// A positive-order differential operator with rational-function coefficients
/// over exact algebraic constants.
/// Removable holes in the input expressions are not retained.
#[pyclass(frozen, eq, name = "PicardFuchsOperator", module = "symrs.hep")]
#[derive(PartialEq)]
struct PyPicardFuchsOperator(PicardFuchsOperator<AlgebraicScalar>);

impl From<PicardFuchsOperator> for PyPicardFuchsOperator {
    fn from(operator: PicardFuchsOperator) -> Self {
        Self(operator.into())
    }
}

#[pymethods]
impl PyPicardFuchsOperator {
    #[new]
    fn new(py: Python<'_>, variable: Variable, coefficients: Vec<Scalar>) -> PyResult<Self> {
        py.detach(|| {
            PicardFuchsOperator::from_exprs(variable.0, coefficients.into_iter().map(|a| a.0))
                .map(Self)
                .map_err(symrs_error)
        })
    }

    #[getter]
    fn variable(&self) -> PyExpr {
        PyExpr::from_expr(Expr::symbol(self.0.variable()))
    }

    /// Coefficients in increasing derivative order.
    #[getter]
    fn coefficients<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let values = py.detach(|| {
            self.0
                .coefficients()
                .iter()
                .map(|a| a.to_expr().map(PyExpr::from_expr).map_err(symrs_error))
                .collect::<PyResult<Vec<_>>>()
        })?;
        PyTuple::new(py, values)
    }

    #[getter]
    fn order(&self) -> usize {
        self.0.order()
    }

    /// Distinct finite poles after making the operator monic. All parameters
    /// must first be specialized. Raises if the roots cannot all be resolved.
    fn singular_points(&self, py: Python<'_>) -> PyResult<Vec<PyExpr>> {
        py.detach(|| {
            self.0
                .singular_points()
                .map(|roots| roots.into_iter().map(PyExpr::from_expr).collect())
        })
        .map_err(symrs_error)
    }

    /// Ascending coefficients of the monic indicial polynomial. None denotes infinity.
    /// Spectators remain symbolic; specialize them before computing a series.
    #[pyo3(signature = (center, *, max_input_degree=None))]
    fn indicial_polynomial(
        &self,
        py: Python<'_>,
        center: Option<Scalar>,
        max_input_degree: Option<usize>,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let limits = frobenius_limits(None, max_input_degree);
        let coefficients = py
            .detach(|| {
                self.0
                    .indicial_polynomial(center.as_ref().map(|c| &c.0), limits)
            })
            .map_err(symrs_error)?;
        match coefficients {
            Local::Rational(values) => fractions(py, &values),
            Local::Algebraic(values) => {
                let values = py
                    .detach(|| {
                        values
                            .iter()
                            .map(AlgebraicScalar::to_expr)
                            .collect::<Result<Vec<_>, _>>()
                    })
                    .map_err(symrs_error)?;
                expression_coefficients(py, values)
            }
            Local::Parametric(never) => match never {},
        }
    }

    /// Solve through the inclusive degree at an exact rational or algebraic center,
    /// or at infinity for None. Algebraic centers may be rational expressions in
    /// radicals or indexed algebraic roots. Exponents must be rational.
    /// All parameters other than the differentiation variable must first be specialized.
    #[pyo3(signature = (center, order, *, max_order=None, max_input_degree=None))]
    fn frobenius(
        &self,
        py: Python<'_>,
        center: Option<Scalar>,
        order: usize,
        max_order: Option<usize>,
        max_input_degree: Option<usize>,
    ) -> PyResult<PyFrobeniusBasis> {
        let limits = frobenius_limits(max_order, max_input_degree);
        py.detach(|| {
            self.0
                .frobenius(center.as_ref().map(|c| &c.0), order, limits)
        })
        .map(PyFrobeniusBasis)
        .map_err(symrs_error)
    }

    /// An analytic solution of L y = source with the given constant term at a finite center.
    /// Other free Taylor coefficients are set to zero.
    #[pyo3(signature = (center, source, constant, order, *, max_order=None, max_input_degree=None))]
    #[allow(clippy::too_many_arguments)]
    fn analytic_solution(
        &self,
        py: Python<'_>,
        center: Scalar,
        source: Scalar,
        constant: Scalar,
        order: usize,
        max_order: Option<usize>,
        max_input_degree: Option<usize>,
    ) -> PyResult<PyFrobeniusSeries> {
        let limits = frobenius_limits(max_order, max_input_degree);
        py.detach(|| {
            self.0
                .analytic_solution(&center.0, &source.0, &constant.0, order, limits)
        })
        .map(PyFrobeniusSeries)
        .map_err(symrs_error)
    }

    fn _repr_latex_(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| {
            let body = operator_latex(&self.0)?;
            Ok(inline_math(&format!(r"\mathcal{{L}}={body}")))
        })
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Picard–Fuchs operator",
            &format!(
                "Exact order-{} linear differential operator",
                self.0.order()
            ),
            &[(
                "Differentiation variable",
                self.0.variable().name().to_owned(),
            )],
        )
    }
}

/// Periods of y² = (x-a)(x-b)(x-c)(x-d), for an ordered sequence of four rational branches.
#[pyclass(frozen, eq, name = "QuarticPeriods", module = "symrs.hep")]
#[derive(PartialEq)]
struct PyQuarticPeriods(QuarticPeriods);

#[pymethods]
impl PyQuarticPeriods {
    #[new]
    fn new(py: Python<'_>, variable: Variable, roots: [Scalar; 4]) -> PyResult<Self> {
        py.detach(|| {
            let [a, b, c, d] = roots;
            let roots = [
                read_rational_function(a)?,
                read_rational_function(b)?,
                read_rational_function(c)?,
                read_rational_function(d)?,
            ];
            QuarticPeriods::new(variable.0, roots)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    /// Legendre parameter m = (c-b)(d-a)/D, not its square root.
    #[getter]
    fn parameter(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| rational_expr(self.0.parameter()))
    }

    /// The radicand D = (c-a)(d-b) of the common period prefactor.
    #[getter]
    fn radicand(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| rational_expr(self.0.radicand()))
    }

    /// Return (2 K(m)/√D, 2 K(1-m)/√D), with the positive root for real a < b < c < d.
    fn complete_periods(&self, py: Python<'_>) -> PyResult<(PyExpr, PyExpr)> {
        let [first, second] = py
            .detach(|| self.0.complete_periods())
            .map_err(symrs_error)?;
        Ok((PyExpr::from_expr(first), PyExpr::from_expr(second)))
    }

    /// The monic operator in the specified variable; constant modulus is unsupported.
    fn operator(&self, py: Python<'_>) -> PyResult<PyPicardFuchsOperator> {
        py.detach(|| self.0.operator())
            .map(PyPicardFuchsOperator::from)
            .map_err(symrs_error)
    }

    /// Exact W/π for the ordered complete periods, with W = y₁ y₂′ − y₁′ y₂.
    fn wronskian_over_pi(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| rational_expr(&self.0.wronskian_over_pi().map_err(symrs_error)?))
    }

    fn _repr_latex_(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| {
            let m = rational_latex_function(self.0.parameter())?;
            let d = rational_latex_function(self.0.radicand())?;
            Ok(inline_math(&format!(
                r"\begin{{aligned}} (y_1,y_2)&=\frac{{2}}{{\sqrt{{D}}}}\bigl(K(m),K(1-m)\bigr)\\ m&={m}\\ D&={d}\end{{aligned}}"
            )))
        })
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Quartic elliptic periods",
            "Legendre reduction of four ordered branch points",
            &[
                ("Periods", "2 K(m)/√D, 2 K(1 − m)/√D".to_owned()),
                (
                    "Wronskian convention",
                    "W/π for the ordered period pair".to_owned(),
                ),
            ],
        )
    }
}

/// The equal-mass sunrise in D = 2 − 2ε with the dimensionless variable s = p²/m².
#[pyclass(frozen, eq, name = "EqualMassSunrise", module = "symrs.hep")]
#[derive(PartialEq)]
struct PyEqualMassSunrise(EqualMassSunrise);

#[pymethods]
impl PyEqualMassSunrise {
    #[new]
    fn new(py: Python<'_>, variable: Variable, regulator: Variable) -> PyResult<Self> {
        py.detach(|| EqualMassSunrise::new(variable.0, regulator.0))
            .map(Self)
            .map_err(symrs_error)
    }

    /// The exact polynomial-in-ε operator for the cut and normalized uncut master.
    #[getter]
    fn operator(&self, py: Python<'_>) -> PyPicardFuchsOperator {
        py.detach(|| PyPicardFuchsOperator::from(self.0.operator().clone()))
    }

    #[getter]
    fn regulator(&self) -> PyExpr {
        PyExpr::from_expr(Expr::symbol(self.0.regulator()))
    }

    /// The source of the tadpole-normalized uncut master (−6); the cut is homogeneous.
    #[getter]
    fn normalized_source(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, &self.0.normalized_source())
    }

    /// Specialize ε to an exact rational. In particular, ε = 0 gives the D = 2 operator.
    fn at_epsilon(
        &self,
        py: Python<'_>,
        epsilon: &Bound<'_, PyAny>,
    ) -> PyResult<PyPicardFuchsOperator> {
        let epsilon = rational(epsilon)?;
        py.detach(|| self.0.at_epsilon(epsilon))
            .map(PyPicardFuchsOperator::from)
            .map_err(symrs_error)
    }

    /// The closed-form D = 2 cut periods, in the rationalizing variable r = √s.
    #[staticmethod]
    fn periods_d2(py: Python<'_>, variable: Variable) -> PyResult<PyQuarticPeriods> {
        py.detach(|| EqualMassSunrise::periods_d2(variable.0))
            .map(PyQuarticPeriods)
            .map_err(symrs_error)
    }

    /// Both branches over Q(ε) at 0, 1, 9 or infinity (None), through the inclusive degree.
    /// At a resonant ε, specialize the operator before computing its Frobenius basis.
    #[pyo3(signature = (center, order, *, max_order=None))]
    fn regulated_frobenius(
        &self,
        py: Python<'_>,
        center: Option<&Bound<'_, PyAny>>,
        order: usize,
        max_order: Option<usize>,
    ) -> PyResult<(PyRegulatedFrobeniusSeries, PyRegulatedFrobeniusSeries)> {
        let center = sunrise_center(center)?;
        let limits = frobenius_limits(max_order, None);
        let [first, second] = py
            .detach(|| self.0.regulated_frobenius(center, order, limits))
            .map_err(symrs_error)?;
        Ok((
            PyRegulatedFrobeniusSeries(first),
            PyRegulatedFrobeniusSeries(second),
        ))
    }

    /// The zero-constant Taylor particular solution of the normalized uncut equation at s = 0.
    #[pyo3(signature = (order, *, max_order=None))]
    fn regulated_particular_at_zero(
        &self,
        py: Python<'_>,
        order: usize,
        max_order: Option<usize>,
    ) -> PyResult<PyRegulatedFrobeniusSeries> {
        py.detach(|| {
            self.0
                .regulated_particular_at_zero(order, frobenius_limits(max_order, None))
        })
        .map(PyRegulatedFrobeniusSeries)
        .map_err(symrs_error)
    }

    fn _repr_latex_(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| {
            let operator = operator_latex(self.0.operator())?;
            let regulator = symbol_latex(self.0.regulator().name());
            Ok(inline_math(&format!(
                r"\begin{{aligned}} D&=2-2{regulator}\\ \mathcal{{L}}&={operator}\end{{aligned}}"
            )))
        })
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Equal-mass sunrise",
            "Dimensionally regulated maximal cut and normalized uncut master",
            &[
                (
                    "Kinematic variable",
                    self.0.operator().variable().name().to_owned(),
                ),
                ("Regulator", self.0.regulator().name().to_owned()),
                ("Uncut source", self.0.normalized_source().to_string()),
            ],
        )
    }
}

/// D = 2 sunrise in s=p². Supply three positive rational masses, not mass squares.
#[pyclass(frozen, eq, name = "UnequalMassSunrise", module = "symrs.hep")]
#[derive(PartialEq)]
struct PyUnequalMassSunrise(UnequalMassSunrise);

#[pymethods]
impl PyUnequalMassSunrise {
    #[new]
    fn new(py: Python<'_>, variable: Variable, masses: [Bound<'_, PyAny>; 3]) -> PyResult<Self> {
        let [a, b, c] = &masses;
        let masses = [rational(a)?, rational(b)?, rational(c)?];
        py.detach(|| UnequalMassSunrise::new(variable.0, masses))
            .map(Self)
            .map_err(symrs_error)
    }

    /// The monic homogeneous period equation in s.
    #[getter]
    fn operator(&self, py: Python<'_>) -> PyResult<PyPicardFuchsOperator> {
        py.detach(|| self.0.operator())
            .map(PyPicardFuchsOperator::from)
            .map_err(symrs_error)
    }

    /// Ordered phase-space cut quartic in the rationalizing variable r=√s.
    fn periods_d2(&self, py: Python<'_>, variable: Variable) -> PyResult<PyQuarticPeriods> {
        py.detach(|| self.0.periods_d2(variable.0))
            .map(PyQuarticPeriods)
            .map_err(symrs_error)
    }

    /// Graph cubic (a1,a2,a3,a4,a6), in the order accepted by ant.EllipticCurveQ.
    fn weierstrass_coefficients(
        &self,
        py: Python<'_>,
        point: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<Py<PyAny>>> {
        let point = rational(point)?;
        let coefficients = py
            .detach(|| self.0.weierstrass_coefficients(point))
            .map_err(symrs_error)?;
        fractions(py, &coefficients)
    }

    /// The j-invariant of the smooth graph cubic, not the phase-space cut quartic.
    fn j_invariant(&self, py: Python<'_>, point: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let point = rational(point)?;
        let j = py
            .detach(|| self.0.j_invariant(point))
            .map_err(symrs_error)?;
        fraction(py, &j)
    }

    fn _repr_latex_(&self) -> String {
        let [a, b, c] = self.0.masses().each_ref().map(rational_latex);
        let s = symbol_latex(self.0.variable().name());
        inline_math(&format!(r"S_{{111}}(D=2;{s};{a},{b},{c})"))
    }

    fn _repr_html_(&self) -> String {
        html::card(
            "Unequal-mass sunrise",
            "D = 2 graph cubic and homogeneous period equation",
            &[
                ("Invariant", self.0.variable().name().to_owned()),
                (
                    "Masses",
                    self.0
                        .masses()
                        .each_ref()
                        .map(ToString::to_string)
                        .join(", "),
                ),
            ],
        )
    }
}

/// A normalized homogeneous local basis in t = s − center (t = 1/s at infinity).
#[pyclass(frozen, eq, name = "FrobeniusBasis", module = "symrs.hep")]
#[derive(PartialEq)]
struct PyFrobeniusBasis(LocalBasis);

#[pymethods]
impl PyFrobeniusBasis {
    #[getter]
    fn first(&self, py: Python<'_>) -> PyFrobeniusSeries {
        py.detach(|| {
            PyFrobeniusSeries(match &self.0 {
                Local::Rational(b) => Local::Rational(b.first().clone()),
                Local::Algebraic(b) => Local::Algebraic(b.first().clone()),
                Local::Parametric(b) => Local::Parametric(b.first().clone()),
            })
        })
    }

    /// The second solution. Raises ValueError for first-order equations.
    #[getter]
    fn second(&self, py: Python<'_>) -> PyResult<PyFrobeniusSeries> {
        py.detach(|| match &self.0 {
            Local::Rational(b) => b.second().cloned().map(Local::Rational),
            Local::Algebraic(b) => b.second().cloned().map(Local::Algebraic),
            Local::Parametric(b) => b.second().cloned().map(Local::Parametric),
        })
        .map(PyFrobeniusSeries)
        .map_err(symrs_error)
    }

    /// All solutions in increasing exponent order, including logarithmic branches.
    #[getter]
    fn solutions(&self, py: Python<'_>) -> Vec<PyFrobeniusSeries> {
        py.detach(|| match &self.0 {
            Local::Rational(b) => b
                .solutions()
                .iter()
                .cloned()
                .map(Local::Rational)
                .map(PyFrobeniusSeries)
                .collect(),
            Local::Algebraic(b) => b
                .solutions()
                .iter()
                .cloned()
                .map(Local::Algebraic)
                .map(PyFrobeniusSeries)
                .collect(),
            Local::Parametric(b) => b
                .solutions()
                .iter()
                .cloned()
                .map(Local::Parametric)
                .map(PyFrobeniusSeries)
                .collect(),
        })
    }

    /// Whether any solution has a nonzero logarithmic part.
    #[getter]
    fn is_logarithmic(&self) -> bool {
        match &self.0 {
            Local::Rational(b) => b.is_logarithmic(),
            Local::Algebraic(b) => b.is_logarithmic(),
            Local::Parametric(b) => b.is_logarithmic(),
        }
    }

    /// Coefficients of scale * t * exp(second / first) for a logarithmic pair of exponent zero.
    fn nome(&self, py: Python<'_>, scale: &Bound<'_, PyAny>) -> PyResult<Vec<Py<PyAny>>> {
        let scale = rational(scale)?;
        let values = py
            .detach(|| match &self.0 {
                Local::Rational(b) => b.nome(&scale).map(Local::Rational),
                Local::Algebraic(b) => b.nome(&scale).map(Local::Algebraic),
                Local::Parametric(b) => b.nome(&scale).map(Local::Parametric),
            })
            .map_err(symrs_error)?;
        python_coefficients(py, &values)
    }

    fn _repr_latex_(&self, py: Python<'_>) -> String {
        py.detach(|| match &self.0 {
            Local::Rational(b) => basis_latex(b),
            Local::Algebraic(b) => basis_latex(b),
            Local::Parametric(b) => basis_latex(b),
        })
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| match &self.0 {
            Local::Rational(b) => basis_html(b),
            Local::Algebraic(b) => basis_html(b),
            Local::Parametric(b) => basis_html(b),
        })
    }
}

/// Exact coefficients in Q or Q(α) of t^r Σ aₙⱼ tⁿ log(t)^j.
#[pyclass(frozen, eq, name = "FrobeniusSeries", module = "symrs.hep")]
#[derive(PartialEq)]
struct PyFrobeniusSeries(LocalSeries);

#[pymethods]
impl PyFrobeniusSeries {
    #[getter]
    fn exponent(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(
            py,
            match &self.0 {
                Local::Rational(s) => s.exponent(),
                Local::Algebraic(s) => s.exponent(),
                Local::Parametric(s) => s.exponent(),
            },
        )
    }

    /// Coefficients of the log-independent part in increasing degree.
    #[getter]
    fn coefficients(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        match &self.0 {
            Local::Rational(s) => fractions(py, s.coefficients()),
            Local::Algebraic(s) => algebraic_coefficients(py, s.coefficients()),
            Local::Parametric(s) => parametric_coefficients(py, s.coefficients()),
        }
    }

    /// Row j contains the coefficients of log(t)^(j+1).
    #[getter]
    fn log_coefficients(&self, py: Python<'_>) -> PyResult<Vec<Vec<Py<PyAny>>>> {
        match &self.0 {
            Local::Rational(s) => s
                .log_coefficients()
                .iter()
                .map(|row| fractions(py, row))
                .collect(),
            Local::Algebraic(s) => s
                .log_coefficients()
                .iter()
                .map(|row| algebraic_coefficients(py, row))
                .collect(),
            Local::Parametric(s) => s
                .log_coefficients()
                .iter()
                .map(|row| parametric_coefficients(py, row))
                .collect(),
        }
    }

    fn _repr_latex_(&self, py: Python<'_>) -> String {
        py.detach(|| match &self.0 {
            Local::Rational(s) => frobenius_latex(s, rational_latex),
            Local::Algebraic(s) => frobenius_latex(s, |a| latex(&a.to_expr())),
            Local::Parametric(s) => frobenius_latex(s, |r| {
                r.to_expr()
                    .map(|expr| latex(&expr))
                    .unwrap_or_else(|_| r.to_string())
            }),
        })
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| match &self.0 {
            Local::Rational(s) => frobenius_html(s, "rational"),
            Local::Algebraic(s) => frobenius_html(s, "algebraic"),
            Local::Parametric(s) => frobenius_html(s, "parametric"),
        })
    }
}

/// The exponent and coefficients of a local series over Q(ε), returned as exact expressions.
#[pyclass(frozen, eq, name = "RegulatedFrobeniusSeries", module = "symrs.hep")]
#[derive(PartialEq)]
struct PyRegulatedFrobeniusSeries(RegulatedFrobeniusSeries);

#[pymethods]
impl PyRegulatedFrobeniusSeries {
    #[getter]
    fn exponent(&self, py: Python<'_>) -> PyResult<PyExpr> {
        py.detach(|| rational_expr(self.0.exponent()))
    }

    /// Coefficients in increasing degree, including a₀ and the requested final degree.
    #[getter]
    fn coefficients(&self, py: Python<'_>) -> PyResult<Vec<PyExpr>> {
        py.detach(|| self.0.coefficients().iter().map(rational_expr).collect())
    }

    fn _repr_latex_(&self, py: Python<'_>) -> PyResult<String> {
        py.detach(|| {
            let coefficients = self.0.coefficients();
            let shown = coefficients
                .iter()
                .take(8)
                .map(rational_latex_function)
                .collect::<PyResult<_>>()?;
            let exponent = rational_latex_function(self.0.exponent())?;
            Ok(series_latex(&exponent, coefficients.len(), shown))
        })
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            series_html(
                "Regulated Frobenius series",
                "Exact rational functions of the regulator",
                self.0.exponent().to_string(),
                self.0.coefficients().len(),
            )
        })
    }
}

fn frobenius_limits(max_order: Option<usize>, max_input_degree: Option<usize>) -> FrobeniusLimits {
    let mut limits = FrobeniusLimits::default();
    if let Some(max_order) = max_order {
        limits = limits.with_max_order(max_order);
    }
    if let Some(max_input_degree) = max_input_degree {
        limits = limits.with_max_input_degree(max_input_degree);
    }
    limits
}

fn python_coefficients(
    py: Python<'_>,
    values: &Local<Vec<BigRational>, Vec<AlgExtElem>, Vec<RationalFunction>>,
) -> PyResult<Vec<Py<PyAny>>> {
    match values {
        Local::Rational(values) => fractions(py, values),
        Local::Algebraic(values) => algebraic_coefficients(py, values),
        Local::Parametric(values) => parametric_coefficients(py, values),
    }
}

fn algebraic_coefficients(py: Python<'_>, values: &[AlgExtElem]) -> PyResult<Vec<Py<PyAny>>> {
    let values = py.detach(|| values.iter().map(AlgExtElem::to_expr).collect::<Vec<_>>());
    expression_coefficients(py, values)
}

fn parametric_coefficients(
    py: Python<'_>,
    values: &[RationalFunction],
) -> PyResult<Vec<Py<PyAny>>> {
    let values = py
        .detach(|| {
            values
                .iter()
                .map(RationalFunction::to_expr)
                .collect::<Result<Vec<_>, _>>()
        })
        .map_err(symrs_error)?;
    expression_coefficients(py, values)
}

fn expression_coefficients(py: Python<'_>, values: Vec<Expr>) -> PyResult<Vec<Py<PyAny>>> {
    values
        .into_iter()
        .map(|value| match value.as_rational() {
            Some(q) => fraction(py, q),
            None => Ok(Py::new(py, PyExpr::from_expr(value))?.into_any()),
        })
        .collect()
}

fn sunrise_center(center: Option<&Bound<'_, PyAny>>) -> PyResult<SunriseSingularity> {
    let Some(center) = center else {
        return Ok(SunriseSingularity::Infinity);
    };
    match rational(center)? {
        value if value.is_zero() => Ok(SunriseSingularity::Zero),
        value if value.is_one() => Ok(SunriseSingularity::Pseudothreshold),
        value if value == BigRational::from_integer(9.into()) => Ok(SunriseSingularity::Threshold),
        _ => Err(PyValueError::new_err(
            "expected a sunrise singularity: 0, 1, 9, or None for infinity",
        )),
    }
}

fn read_rational_function(value: Scalar) -> PyResult<RationalFunction> {
    RationalFunction::from_expr_algebraic(&value.0).map_err(symrs_error)
}

fn rational_expr(value: &RationalFunction) -> PyResult<PyExpr> {
    value.to_expr().map(PyExpr::from_expr).map_err(symrs_error)
}

fn basis_latex<C>(basis: &FrobeniusBasis<C>) -> String {
    let rows = basis.solutions().iter().enumerate().map(|(i, solution)| {
                let r = rational_latex(solution.exponent());
                let degree = solution.coefficients().len() - 1;
                let logs = solution.log_coefficients().len();
                format!(r"y_{{{}}}(t)&=t^{{{r}}}\sum_{{n=0}}^{{{degree}}}\sum_{{j=0}}^{{{logs}}}a^{{({})}}_{{n,j}}t^n\log^j(t)", i+1, i+1)
            }).collect::<Vec<_>>().join(r"\\");
    inline_math(&format!(r"\begin{{aligned}}{rows}\end{{aligned}}"))
}

fn basis_html<C>(basis: &FrobeniusBasis<C>) -> String {
    let rows = basis
        .solutions()
        .iter()
        .enumerate()
        .map(|(i, solution)| {
            vec![
                (i + 1).to_string(),
                solution.exponent().to_string(),
                solution.log_coefficients().len().to_string(),
            ]
        })
        .collect::<Vec<_>>();
    html::card(
        "Frobenius basis",
        "Local rational-exponent solutions",
        &[(
            "Maximum degree",
            (basis.first().coefficients().len() - 1).to_string(),
        )],
    ) + &html::table(&["Solution", "Exponent", "Log degree"], &rows)
}

fn frobenius_latex<C>(series: &FrobeniusSeries<C>, render: impl Fn(&C) -> String) -> String {
    let coefficients = series.coefficients();
    let logs = series.log_coefficients().len();
    if logs > 0 {
        let r = rational_latex(series.exponent());
        let degree = coefficients.len() - 1;
        return inline_math(&format!(
            r"t^{{{r}}}\sum_{{n=0}}^{{{degree}}}\sum_{{j=0}}^{{{logs}}}a_{{n,j}}t^n\log^j(t)"
        ));
    }
    let shown = coefficients.iter().take(8).map(render).collect();
    series_latex(
        &rational_latex(series.exponent()),
        coefficients.len(),
        shown,
    )
}

fn frobenius_html<C>(series: &FrobeniusSeries<C>, kind: &str) -> String {
    series_html(
        "Frobenius series",
        &format!(
            "Exact {kind} coefficients, log degree {}",
            series.log_coefficients().len()
        ),
        series.exponent().to_string(),
        series.coefficients().len(),
    )
}

fn operator_latex<C: Clone + Into<AlgebraicScalar>>(
    operator: &PicardFuchsOperator<C>,
) -> PyResult<String> {
    let variable = symbol_latex(operator.variable().name());
    let mut terms = Vec::new();
    for (n, coefficient) in operator.coefficients().iter().enumerate().rev() {
        let coefficient: AlgebraicScalar = coefficient.clone().into();
        if coefficient.is_zero() {
            continue;
        }
        let a = latex(&coefficient.to_expr().map_err(symrs_error)?);
        let d = if n == 0 {
            String::new()
        } else {
            format!(r"\partial_{{{variable}}}^{{{n}}}")
        };
        terms.push(format!(r"\left({a}\right){d}"));
    }
    Ok(terms.join("+"))
}

fn series_latex(exponent: &str, count: usize, mut shown: Vec<String>) -> String {
    if shown.len() < count {
        shown.push(r"\ldots".to_owned());
    }
    let coefficients = shown.join(",");
    let series = power_series_latex(exponent, count - 1, 'a');
    inline_math(&format!(
        r"{series},\qquad \mathbf{{a}}=\left({coefficients}\right)"
    ))
}

fn power_series_latex(exponent: &str, degree: usize, coefficient: char) -> String {
    format!(r"t^{{{exponent}}}\sum_{{n=0}}^{{{degree}}}{coefficient}_n t^n")
}

fn series_html(title: &str, subtitle: &str, exponent: String, count: usize) -> String {
    html::card(
        title,
        subtitle,
        &[
            ("Exponent", exponent),
            ("Maximum degree", (count - 1).to_string()),
        ],
    )
}

fn rational_latex_function(value: &RationalFunction) -> PyResult<String> {
    value
        .to_expr()
        .map(|expression| latex(&expression))
        .map_err(symrs_error)
}
