//! Exact formal series, coefficient asymptotics, Ore operators, and q-hypergeometric certificates.

mod multivariate_diagonal;
mod ore;
mod q_hypergeom;

use std::fmt::Write;

use num_traits::{One, Signed};
use pyo3::exceptions::{PyOverflowError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyString};
use symrs::holonomic::combinatorics::{self, CoefficientAsymptotic};
use symrs::holonomic::{self, HolonomicFunction, HolonomicLimits, PRecursiveSequence};
use symrs::{Expr, Polynomial, RationalFunction, RealAlgebraic, Symbol, UniPolynomial};

use crate::coerce as exact;
use crate::core::PyExpr;
use crate::core::latex::{inline_math, latex, rational_latex};
use crate::solvers::roots::real_algebraic_latex;
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyHolonomicLimits>()?;
    module.add_class::<PyHolonomicFunction>()?;
    module.add_class::<PyPRecursiveSequence>()?;
    module.add_class::<PyCoefficientAsymptotic>()?;
    module.add_class::<PyIsolatedReal>()?;
    module.add_function(wrap_pyfunction!(diagonal, module)?)?;
    module.add_function(wrap_pyfunction!(_diagonal_square_root, module)?)?;
    module.add_function(wrap_pyfunction!(rational_asymptotic, module)?)?;
    module.add_function(wrap_pyfunction!(square_root_asymptotic, module)?)?;
    multivariate_diagonal::register(module)?;
    q_hypergeom::register(module)?;
    ore::register(module)
}

/// Budgets for exact Taylor coefficients, recurrences and closure systems.
/// Defaults: 65,536 terms, degree 1,024, 1,048,576 matrix entries, 262,144 bits.
#[pyclass(frozen, name = "HolonomicLimits", module = "symrs.holonomic")]
struct PyHolonomicLimits(HolonomicLimits);

crate::support::py_limits! {
    PyHolonomicLimits(HolonomicLimits);
    accessors {
        terms: usize => with_terms,
        degree: usize => with_degree,
        matrix_entries: usize => with_matrix_entries,
        coefficient_bits: u64 => with_coefficient_bits,
    }
    unbounded: "Remove policy budgets while retaining overflow and allocation checks.";
    html("Holonomic limits", "Exact series and closure budgets") |limits| {
        "Terms" => limits.terms(),
        "Degree or order" => limits.degree(),
        "Matrix entries" => limits.matrix_entries(),
        "Coefficient bits" => limits.coefficient_bits(),
    }
}

/// An exact D-finite Taylor series at zero.
#[pyclass(frozen, name = "HolonomicFunction", module = "symrs.holonomic")]
struct PyHolonomicFunction(HolonomicFunction);

#[pymethods]
impl PyHolonomicFunction {
    fn _repr_latex_(&self) -> String {
        let operator = annihilator_latex(&self.0);
        let center = rational_latex(self.0.center());
        inline_math(&format!(
            r"\left({operator}\right)f = 0,\quad D=\frac{{\mathrm{{d}}}}{{\mathrm{{d}}t}},\quad t=x-x_0,\quad x_0={center}"
        ))
    }

    /// Construct the Taylor series of exp(x).
    #[staticmethod]
    #[pyo3(signature = (*, limits=None))]
    fn exp(limits: Option<&PyHolonomicLimits>) -> PyResult<Self> {
        HolonomicFunction::exp(PyHolonomicLimits::native(limits))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Construct the Taylor series of sin(x).
    #[staticmethod]
    #[pyo3(signature = (*, limits=None))]
    fn sin(limits: Option<&PyHolonomicLimits>) -> PyResult<Self> {
        HolonomicFunction::sin(PyHolonomicLimits::native(limits))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Construct the Taylor series of cos(x).
    #[staticmethod]
    #[pyo3(signature = (*, limits=None))]
    fn cos(limits: Option<&PyHolonomicLimits>) -> PyResult<Self> {
        HolonomicFunction::cos(PyHolonomicLimits::native(limits))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Construct the Taylor series of the Bessel function J_n(x).
    #[staticmethod]
    #[pyo3(signature = (index, *, limits=None))]
    fn bessel_j(
        py: Python<'_>,
        index: usize,
        limits: Option<&PyHolonomicLimits>,
    ) -> PyResult<Self> {
        let limits = PyHolonomicLimits::native(limits);
        py.detach(|| HolonomicFunction::bessel_j(index, limits))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Construct the ordinary generating function of 1, 1, 2, 5, ... .
    #[staticmethod]
    #[pyo3(signature = (*, limits=None))]
    fn catalan_ogf(limits: Option<&PyHolonomicLimits>) -> PyResult<Self> {
        HolonomicFunction::catalan_ogf(PyHolonomicLimits::native(limits))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Construct the ordinary generating function of 0, 1, 1, 2, ... .
    #[staticmethod]
    #[pyo3(signature = (*, limits=None))]
    fn fibonacci_ogf(limits: Option<&PyHolonomicLimits>) -> PyResult<Self> {
        HolonomicFunction::fibonacci_ogf(PyHolonomicLimits::native(limits))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Return the sum of two series.
    fn add(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.add(&other.0))
            .map(Self)
            .map_err(symrs_error)
    }

    fn __add__(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        self.add(py, other)
    }

    /// Return the ordinary (Cauchy) product of two series.
    fn mul(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.mul(&other.0))
            .map(Self)
            .map_err(symrs_error)
    }

    fn __mul__(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        self.mul(py, other)
    }

    /// Differentiate the series.
    fn differentiate(&self, py: Python<'_>) -> PyResult<Self> {
        py.detach(|| self.0.differentiate())
            .map(Self)
            .map_err(symrs_error)
    }

    /// Integrate the series with the given exact constant term (zero by default).
    #[pyo3(signature = (value_at_center=None))]
    fn integrate(
        &self,
        py: Python<'_>,
        value_at_center: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let constant = value_at_center
            .map(exact::rational)
            .transpose()?
            .unwrap_or_default();
        py.detach(|| self.0.integrate(constant))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Multiply corresponding Taylor coefficients, without a convolution.
    fn hadamard(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.hadamard_product(&other.0))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Return the first count Taylor coefficients as fractions.Fraction values.
    fn terms(&self, py: Python<'_>, count: usize) -> PyResult<Vec<Py<PyAny>>> {
        let coefficients = py
            .detach(|| self.0.coefficients(count))
            .map_err(symrs_error)?;
        exact::fractions(py, &coefficients)
    }

    /// Return a polynomial recurrence for the Taylor coefficients.
    fn to_recurrence(&self, py: Python<'_>) -> PyResult<PyPRecursiveSequence> {
        py.detach(|| self.0.to_recurrence())
            .map(PyPRecursiveSequence)
            .map_err(symrs_error)
    }
}

/// Exact sequence satisfying sum_j p_j(n) a[n + j] = 0 for n >= 0.
#[pyclass(frozen, name = "PRecursiveSequence", module = "symrs.holonomic")]
struct PyPRecursiveSequence(PRecursiveSequence);

#[pymethods]
impl PyPRecursiveSequence {
    fn _repr_latex_(&self) -> String {
        let polynomials = self.0.shift_coefficients();
        let order = polynomials.len() - 1;
        let index = Symbol::new("n");
        let coefficients = polynomials
            .map(|polynomial| latex(&polynomial.to_polynomial(&index).to_expr()))
            .collect::<Vec<_>>()
            .join(", ");
        inline_math(&format!(
            r"\sum_{{j=0}}^{{{order}}}p_j(n)\,a_{{n+j}}=0\quad(n\ge 0),\qquad \bigl(p_j(n)\bigr)_{{j=0}}^{{{order}}}=\left({coefficients}\right)"
        ))
    }

    /// Construct from polynomial coefficients in forward shift order and exact initial terms.
    /// The polynomial variable defaults to n.
    #[new]
    #[pyo3(signature = (coefficients, initial, *, variable=None, limits=None))]
    fn new(
        py: Python<'_>,
        coefficients: &Bound<'_, PyAny>,
        initial: &Bound<'_, PyAny>,
        variable: Option<&Bound<'_, PyAny>>,
        limits: Option<&PyHolonomicLimits>,
    ) -> PyResult<Self> {
        let variable = recurrence_variable(variable)?;
        let limits = PyHolonomicLimits::native(limits);
        let coefficients =
            bounded_items(coefficients, limits.degree().saturating_add(1), exact::expr)?;
        let initial = bounded_items(initial, limits.terms(), exact::rational)?;
        py.detach(|| {
            let polynomials = coefficients
                .iter()
                .map(|p| univariate(p, &variable, limits))
                .collect::<PyResult<_>>()?;
            PRecursiveSequence::new(polynomials, initial, limits)
                .map(Self)
                .map_err(symrs_error)
        })
    }

    /// Return the coefficient polynomials p_j in forward shift order.
    #[pyo3(signature = (variable=None))]
    fn shift_coefficients(&self, variable: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<PyExpr>> {
        let variable = recurrence_variable(variable)?;
        Ok(exact::wrap_exprs(
            self.0
                .shift_coefficients()
                .map(|p| p.to_polynomial(&variable).to_expr()),
        ))
    }

    /// Return the first count sequence terms as fractions.Fraction values.
    fn terms(&self, py: Python<'_>, count: usize) -> PyResult<Vec<Py<PyAny>>> {
        let terms = py.detach(|| self.0.terms(count)).map_err(symrs_error)?;
        exact::fractions(py, &terms)
    }

    /// Multiply corresponding terms.
    fn hadamard(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.hadamard_product(&other.0))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Convolve sequence terms, equivalently multiplying their generating functions.
    fn cauchy_product(&self, py: Python<'_>, other: &Self) -> PyResult<Self> {
        py.detach(|| self.0.cauchy_product(&other.0))
            .map(Self)
            .map_err(symrs_error)
    }

    /// Return the ordinary generating function of the sequence.
    fn to_holonomic(&self, py: Python<'_>) -> PyResult<PyHolonomicFunction> {
        py.detach(|| self.0.to_holonomic())
            .map(PyHolonomicFunction)
            .map_err(symrs_error)
    }
}

/// Extract the diagonal of a rational function regular at the origin.
#[pyfunction]
#[pyo3(signature = (f, x, y, *, limits=None))]
fn diagonal(
    py: Python<'_>,
    f: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    limits: Option<&PyHolonomicLimits>,
) -> PyResult<PyHolonomicFunction> {
    let limits = PyHolonomicLimits::native(limits);
    let f = exact::expr(f)?;
    let x = PyExpr::coerce_symbol(x)?;
    let y = PyExpr::coerce_symbol(y)?;
    py.detach(|| {
        holonomic::diagonal(&rational_function(&f)?, &x, &y, limits)
            .map(PyHolonomicFunction)
            .map_err(symrs_error)
    })
}

/// Extract the diagonal of f * sqrt(radicand), with the square root equal to 1 at the origin.
#[pyfunction]
#[pyo3(signature = (f, radicand, x, y, *, limits=None))]
fn _diagonal_square_root(
    py: Python<'_>,
    f: &Bound<'_, PyAny>,
    radicand: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    limits: Option<&PyHolonomicLimits>,
) -> PyResult<PyHolonomicFunction> {
    let limits = PyHolonomicLimits::native(limits);
    let f = exact::expr(f)?;
    let radicand = exact::expr(radicand)?;
    let x = PyExpr::coerce_symbol(x)?;
    let y = PyExpr::coerce_symbol(y)?;
    py.detach(|| {
        holonomic::diagonal_square_root(
            &rational_function(&f)?,
            &rational_function(&radicand)?,
            &x,
            &y,
            limits,
        )
        .map(PyHolonomicFunction)
        .map_err(symrs_error)
    })
}

/// Certified leading coefficient asymptotic: c * singularity**(-n) * n**exponent.
#[pyclass(frozen, name = "CoefficientAsymptotic", module = "symrs.holonomic")]
struct PyCoefficientAsymptotic(CoefficientAsymptotic);

#[pymethods]
impl PyCoefficientAsymptotic {
    fn _repr_latex_(&self) -> String {
        let rho = real_algebraic_latex(self.0.singularity());
        let beta = rational_latex(self.0.exponent());
        let amplitude = real_algebraic_latex(self.0.algebraic_factor());
        let coefficient = if self.0.has_inverse_sqrt_pi() {
            format!(r"\frac{{{amplitude}}}{{\sqrt{{\pi}}}}")
        } else {
            amplitude
        };
        inline_math(&format!(
            r"a_n\sim c\,\rho^{{-n}}n^{{{beta}}},\quad \rho={rho},\quad c={coefficient}"
        ))
    }

    /// The unique positive dominant singularity.
    #[getter]
    fn singularity(&self) -> PyIsolatedReal {
        PyIsolatedReal(self.0.singularity().clone())
    }

    /// The exact power of n.
    #[getter]
    fn exponent(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        exact::fraction(py, self.0.exponent())
    }

    /// The exact algebraic factor of c, before any inverse square root of pi.
    #[getter]
    fn algebraic_factor(&self) -> PyIsolatedReal {
        PyIsolatedReal(self.0.algebraic_factor().clone())
    }

    /// Whether c includes the factor 1/sqrt(pi).
    #[getter]
    fn has_inverse_sqrt_pi(&self) -> bool {
        self.0.has_inverse_sqrt_pi()
    }
}

/// An exact real number described by a defining polynomial and an open isolating interval.
#[pyclass(frozen, name = "IsolatedReal", module = "symrs.holonomic")]
struct PyIsolatedReal(RealAlgebraic);

#[pymethods]
impl PyIsolatedReal {
    fn _repr_latex_(&self) -> String {
        inline_math(&real_algebraic_latex(&self.0))
    }

    /// A polynomial whose only root in the interval is this real number.
    #[getter]
    fn defining_polynomial(&self) -> PyExpr {
        PyExpr::from_expr(self.0.defining_polynomial().to_expr())
    }

    /// The strictly enclosing interval as two fractions.Fraction endpoints.
    #[getter]
    fn interval(&self, py: Python<'_>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let interval = self.0.isolating_interval();
        Ok((
            exact::fraction(py, interval.lower())?,
            exact::fraction(py, interval.upper())?,
        ))
    }
}

/// Transfer a uniquely dominant positive pole of a rational generating function.
#[pyfunction]
#[pyo3(signature = (f, variable, *, limits=None))]
fn rational_asymptotic(
    py: Python<'_>,
    f: &Bound<'_, PyAny>,
    variable: &Bound<'_, PyAny>,
    limits: Option<&PyHolonomicLimits>,
) -> PyResult<PyCoefficientAsymptotic> {
    let f = exact::expr(f)?;
    let variable = PyExpr::coerce_symbol(variable)?;
    let limits = PyHolonomicLimits::native(limits);
    py.detach(|| {
        combinatorics::rational_asymptotic(&rational_function(&f)?, &variable, limits)
            .map(PyCoefficientAsymptotic)
            .map_err(symrs_error)
    })
}

/// Transfer the positive branch of (a + b sqrt(c)) / d, for polynomials a, b, c, d.
#[pyfunction]
#[pyo3(signature = (a, b, c, d, variable, *, limits=None))]
fn square_root_asymptotic(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    c: &Bound<'_, PyAny>,
    d: &Bound<'_, PyAny>,
    variable: &Bound<'_, PyAny>,
    limits: Option<&PyHolonomicLimits>,
) -> PyResult<PyCoefficientAsymptotic> {
    let [a, b, c, d] = [
        exact::expr(a)?,
        exact::expr(b)?,
        exact::expr(c)?,
        exact::expr(d)?,
    ];
    let variable = PyExpr::coerce_symbol(variable)?;
    let limits = PyHolonomicLimits::native(limits);
    py.detach(|| {
        combinatorics::square_root_asymptotic(
            &univariate(&a, &variable, limits)?,
            &univariate(&b, &variable, limits)?,
            &univariate(&c, &variable, limits)?,
            &univariate(&d, &variable, limits)?,
            &variable,
            limits,
        )
        .map(PyCoefficientAsymptotic)
        .map_err(symrs_error)
    })
}

fn annihilator_latex(function: &HolonomicFunction) -> String {
    let mut body = String::new();
    for (degree, order, coefficient) in function.annihilator().terms() {
        body.push_str(match (body.is_empty(), coefficient.is_negative()) {
            (true, false) => "",
            (true, true) => "-",
            (false, false) => " + ",
            (false, true) => " - ",
        });
        let magnitude = coefficient.abs();
        if !magnitude.is_one() || (degree == 0 && order == 0) {
            body.push_str(&rational_latex(&magnitude));
        }
        match degree {
            0 => (),
            1 => body.push('t'),
            _ => write!(body, "t^{{{degree}}}").unwrap(),
        }
        match order {
            0 => (),
            1 => body.push('D'),
            _ => write!(body, "D^{{{order}}}").unwrap(),
        }
    }
    body
}

fn recurrence_variable(variable: Option<&Bound<'_, PyAny>>) -> PyResult<Symbol> {
    variable.map_or_else(|| Ok(Symbol::new("n")), PyExpr::coerce_symbol)
}

fn univariate(
    expression: &Expr,
    variable: &Symbol,
    limits: HolonomicLimits,
) -> PyResult<UniPolynomial> {
    let polynomial = Polynomial::from_expr(expression).map_err(symrs_error)?;
    limits
        .dense_polynomial(&polynomial, variable)
        .map_err(symrs_error)
}

fn bounded_items<T>(
    value: &Bound<'_, PyAny>,
    maximum: usize,
    convert: impl Fn(&Bound<'_, PyAny>) -> PyResult<T>,
) -> PyResult<Vec<T>> {
    if value.is_instance_of::<PyString>() || value.is_instance_of::<PyBytes>() {
        return Err(PyTypeError::new_err(
            "expected an iterable of exact values, not text or bytes",
        ));
    }
    let mut items = Vec::new();
    for item in value.try_iter()? {
        if items.len() == maximum {
            return Err(PyOverflowError::new_err(format!(
                "expected at most {maximum} values"
            )));
        }
        if items.len().saturating_mul(size_of::<T>()) >= 1 << 30 {
            return Err(PyOverflowError::new_err("series input exceeds one GiB"));
        }
        symrs::check_cancelled().map_err(symrs_error)?;
        items.push(convert(&item?)?);
    }
    Ok(items)
}

fn rational_function(value: &Expr) -> PyResult<RationalFunction> {
    RationalFunction::from_expr_algebraic(value).map_err(symrs_error)
}

fn rational_expression(value: &RationalFunction) -> PyResult<PyExpr> {
    value.to_expr().map(PyExpr::from_expr).map_err(symrs_error)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn holonomic_limits_expose_native_defaults_and_unbounded_budgets() -> PyResult<()> {
        Python::initialize();
        Python::attach(|py| {
            let class = py.get_type::<PyHolonomicLimits>();
            let signature = class.getattr("__text_signature__")?.extract::<String>()?;
            assert_eq!(
                signature.replace(' ', ""),
                "(*,terms=None,degree=None,matrix_entries=None,coefficient_bits=None)"
            );
            let kwargs = pyo3::types::PyDict::new(py);
            kwargs.set_item("terms", 0)?;
            let limits = class.call((), Some(&kwargs))?;
            assert_eq!(limits.getattr("terms")?.extract::<usize>()?, 0);
            assert_eq!(
                limits.getattr("degree")?.extract::<usize>()?,
                HolonomicLimits::default().degree()
            );
            let free = class.call_method0("unbounded")?;
            assert_eq!(
                free.getattr("terms")?.extract::<usize>()?,
                HolonomicLimits::unbounded().terms()
            );
            Ok(())
        })
    }
}
