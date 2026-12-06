//! Exact elliptic cut periods and local solutions of their Picard–Fuchs equations.

use num_rational::BigRational;
use num_traits::{One, Zero};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use symrs::{Expr, RationalFunction};
use symrs_hep::flow::elliptic::{
    EqualMassSunrise, FrobeniusBasis, FrobeniusCenter, FrobeniusLimits, FrobeniusSeries,
    PicardFuchsOperator, QuarticPeriods, RegulatedFrobeniusSeries, SunriseSingularity,
};

use crate::coerce::{Scalar, Variable, fraction, rational};
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex, rational_latex, symbol_latex};
use crate::display::html;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyPicardFuchsOperator>()?;
    module.add_class::<PyQuarticPeriods>()?;
    module.add_class::<PyEqualMassSunrise>()?;
    module.add_class::<PyFrobeniusBasis>()?;
    module.add_class::<PyFrobeniusSeries>()?;
    module.add_class::<PyRegulatedFrobeniusSeries>()
}

/// A second-order operator with left coefficients in the exact rational-function field.
/// Removable holes in the input expressions are not retained.
#[pyclass(frozen, eq, name = "PicardFuchsOperator", module = "symrs.hep")]
#[derive(PartialEq)]
struct PyPicardFuchsOperator(PicardFuchsOperator);

#[pymethods]
impl PyPicardFuchsOperator {
    #[new]
    fn new(py: Python<'_>, variable: Variable, coefficients: [Scalar; 3]) -> PyResult<Self> {
        py.detach(|| {
            let [a0, a1, a2] = coefficients;
            let coefficients = [
                read_rational_function(a0)?,
                read_rational_function(a1)?,
                read_rational_function(a2)?,
            ];
            PicardFuchsOperator::new(variable.0, coefficients)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    #[getter]
    fn variable(&self) -> PyExpr {
        PyExpr::from_expr(Expr::symbol(self.0.variable()))
    }

    /// The coefficients (a0, a1, a2) of a0 + a1*d/ds + a2*d²/ds².
    #[getter]
    fn coefficients(&self, py: Python<'_>) -> PyResult<(PyExpr, PyExpr, PyExpr)> {
        py.detach(|| {
            let [a0, a1, a2] = self.0.coefficients();
            Ok((rational_expr(a0)?, rational_expr(a1)?, rational_expr(a2)?))
        })
    }

    /// Solve through the inclusive degree at an exact rational center, or at infinity for None.
    /// All parameters other than the differentiation variable must first be specialized.
    #[pyo3(signature = (center, order, *, max_order=None, max_input_degree=None))]
    fn frobenius(
        &self,
        py: Python<'_>,
        center: Option<&Bound<'_, PyAny>>,
        order: usize,
        max_order: Option<usize>,
        max_input_degree: Option<usize>,
    ) -> PyResult<PyFrobeniusBasis> {
        let center = match center {
            Some(value) => FrobeniusCenter::Finite(rational(value)?),
            None => FrobeniusCenter::Infinity,
        };
        let limits = frobenius_limits(max_order, max_input_degree);
        py.detach(|| self.0.frobenius(center, order, limits))
            .map(PyFrobeniusBasis)
            .map_err(symrs_error)
    }

    /// An analytic solution of L y = source with the given constant term at a finite center.
    /// The free first derivative at an ordinary point is set to zero.
    #[pyo3(signature = (center, source, constant, order, *, max_order=None, max_input_degree=None))]
    #[allow(clippy::too_many_arguments)]
    fn analytic_solution(
        &self,
        py: Python<'_>,
        center: &Bound<'_, PyAny>,
        source: Scalar,
        constant: &Bound<'_, PyAny>,
        order: usize,
        max_order: Option<usize>,
        max_input_degree: Option<usize>,
    ) -> PyResult<PyFrobeniusSeries> {
        let center = rational(center)?;
        let constant = rational(constant)?;
        let limits = frobenius_limits(max_order, max_input_degree);
        py.detach(|| {
            let source = read_rational_function(source)?;
            self.0
                .analytic_solution(center, &source, constant, order, limits)
                .map(PyFrobeniusSeries)
                .map_err(symrs_error)
        })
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
            "Exact second-order linear differential operator",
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
            .map(PyPicardFuchsOperator)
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
        py.detach(|| PyPicardFuchsOperator(self.0.operator().clone()))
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
            .map(PyPicardFuchsOperator)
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

/// A normalized homogeneous local basis in t = s − center (t = 1/s at infinity).
#[pyclass(frozen, eq, name = "FrobeniusBasis", module = "symrs.hep")]
#[derive(PartialEq)]
struct PyFrobeniusBasis(FrobeniusBasis);

#[pymethods]
impl PyFrobeniusBasis {
    #[getter]
    fn first(&self, py: Python<'_>) -> PyFrobeniusSeries {
        py.detach(|| PyFrobeniusSeries(self.0.first().clone()))
    }

    /// The regular part of the second solution when is_logarithmic is true.
    #[getter]
    fn second(&self, py: Python<'_>) -> PyFrobeniusSeries {
        py.detach(|| PyFrobeniusSeries(self.0.second().clone()))
    }

    /// If true, the full second solution is second + first * log(t).
    #[getter]
    fn is_logarithmic(&self) -> bool {
        self.0.is_logarithmic()
    }

    /// Coefficients of scale * t * exp(second / first) for a logarithmic pair of exponent zero.
    fn nome(&self, py: Python<'_>, scale: &Bound<'_, PyAny>) -> PyResult<Vec<Py<PyAny>>> {
        let scale = rational(scale)?;
        let coefficients = py.detach(|| self.0.nome(&scale)).map_err(symrs_error)?;
        fractions(py, &coefficients)
    }

    fn _repr_latex_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let first = self.0.first();
            let second = self.0.second();
            let degree = first.coefficients().len() - 1;
            let first = power_series_latex(&rational_latex(first.exponent()), degree, 'a');
            let second = power_series_latex(&rational_latex(second.exponent()), degree, 'b');
            let log = if self.0.is_logarithmic() {
                r"+y_1(t)\log t"
            } else {
                ""
            };
            inline_math(&format!(
                r"\begin{{aligned}} y_1(t)&={first}\\ y_2(t)&={second}{log}\end{{aligned}}"
            ))
        })
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let first = self.0.first();
            let second = self.0.second();
            let count = first.coefficients().len();
            let rows: Vec<_> = first
                .coefficients()
                .iter()
                .zip(second.coefficients())
                .take(8)
                .enumerate()
                .map(|(degree, (a, b))| vec![degree.to_string(), a.to_string(), b.to_string()])
                .collect();
            let subtitle = if self.0.is_logarithmic() {
                "The second solution is its regular part plus the first solution times log(t)."
            } else {
                "Two Frobenius solutions in the local coordinate t."
            };
            html::card(
                "Frobenius basis",
                subtitle,
                &[(
                    "Exponents",
                    format!("{}, {}", first.exponent(), second.exponent()),
                )],
            ) + &html::details(
                &format!("Coefficient rows ({} of {count})", rows.len()),
                &html::table(&["Degree", "First", "Second (non-log terms)"], &rows),
            )
        })
    }
}

/// The exponent and exact coefficients of a local series t^r Σ aₙtⁿ.
#[pyclass(frozen, eq, name = "FrobeniusSeries", module = "symrs.hep")]
#[derive(PartialEq)]
struct PyFrobeniusSeries(FrobeniusSeries);

#[pymethods]
impl PyFrobeniusSeries {
    #[getter]
    fn exponent(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fraction(py, self.0.exponent())
    }

    /// Coefficients in increasing degree, including a₀ and the requested final degree.
    #[getter]
    fn coefficients(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        fractions(py, self.0.coefficients())
    }

    fn _repr_latex_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            let coefficients = self.0.coefficients();
            let shown = coefficients.iter().take(8).map(rational_latex).collect();
            series_latex(
                &rational_latex(self.0.exponent()),
                coefficients.len(),
                shown,
            )
        })
    }

    fn _repr_html_(&self, py: Python<'_>) -> String {
        py.detach(|| {
            series_html(
                "Frobenius series",
                "Exact rational coefficients",
                self.0.exponent().to_string(),
                self.0.coefficients().len(),
            )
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

fn fractions(py: Python<'_>, values: &[BigRational]) -> PyResult<Vec<Py<PyAny>>> {
    values.iter().map(|value| fraction(py, value)).collect()
}

fn operator_latex(operator: &PicardFuchsOperator) -> PyResult<String> {
    let variable = symbol_latex(operator.variable().name());
    let [a0, a1, a2] = operator.coefficients();
    let a0 = rational_latex_function(a0)?;
    let a1 = rational_latex_function(a1)?;
    let a2 = rational_latex_function(a2)?;
    Ok(format!(
        r"\left({a2}\right)\partial_{{{variable}}}^2+\left({a1}\right)\partial_{{{variable}}}+\left({a0}\right)"
    ))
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
