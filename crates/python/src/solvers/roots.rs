//! Exact real-root isolation and real polynomial-system solving.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use pyo3::exceptions::{PyOverflowError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyAnyMethods, PyModule, PyString, PyTuple};
use symrs::math::solving::polynomial_solver::real_roots_of_algebraic_expression;
use symrs::math::solving::real_rur::solve_distinct_real_polynomial_system;
use symrs::{
    Expr, ExprView, GroebnerLimits, Polynomial, RealAlgebraic, RealAlgebraicError,
    RealAlgebraicLimits, RealAlgebraicResource, Symbol, UniPolynomial, real_roots as isolate_roots,
    solve_real_polynomial_system, solve_real_polynomial_system_rur, square_free_factorization,
};

use crate::algebra::PyPolynomial;
use crate::core::assumptions::strip_symbol_declarations_for;
use crate::core::latex::{inline_math, latex, rational_latex};
use crate::core::{PyExpr, PyFloat};
use crate::support::symrs_error;

const MAX_APPROX_DIGITS: u32 = 1_000;

/// An exact real algebraic root, represented by a certified rational interval.
#[pyclass(frozen, module = "symrs")]
pub(crate) struct RealRoot {
    pub(crate) value: RealAlgebraic,
    pub(crate) multiplicity: Option<u32>,
}

#[pymethods]
impl RealRoot {
    fn _repr_latex_(&self) -> String {
        let root = real_algebraic_latex(&self.value);
        match self.multiplicity {
            Some(multiplicity) => {
                inline_math(&format!(r"{root}\quad\text{{multiplicity }}{multiplicity}"))
            }
            None => inline_math(&root),
        }
    }

    /// The open isolating interval as two fractions.Fraction endpoints.
    #[getter]
    fn interval<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
        let fraction = py.import("fractions")?.getattr("Fraction")?;
        let interval = self.value.isolating_interval();
        let endpoint = |value: &BigRational| fraction.call1((value.numer(), value.denom()));
        Ok((endpoint(interval.lower())?, endpoint(interval.upper())?))
    }

    /// Multiplicity in the input polynomial, or None for a system coordinate.
    #[getter]
    fn multiplicity(&self) -> Option<u32> {
        self.multiplicity
    }

    /// Return a symrs.Float approximation at the requested precision (1–1000 digits).
    #[pyo3(signature = (digits = 15))]
    fn approx(&self, py: Python<'_>, digits: u32) -> PyResult<PyFloat> {
        if !(1..=MAX_APPROX_DIGITS).contains(&digits) {
            return Err(PyValueError::new_err(format!(
                "digits must be between 1 and {MAX_APPROX_DIGITS}"
            )));
        }
        let midpoint = py
            .detach(|| approximate(&self.value, digits))
            .map_err(symrs_error)?;
        Ok(PyFloat::with_digits(midpoint, Some(digits)))
    }

    fn __float__(&self, py: Python<'_>) -> PyResult<f64> {
        py.detach(|| approximate(&self.value, 17))
            .map_err(symrs_error)?
            .to_f64()
            .filter(|value| value.is_finite())
            .ok_or_else(|| PyOverflowError::new_err("real root is outside the float range"))
    }
}

pub(crate) fn real_algebraic_latex(value: &RealAlgebraic) -> String {
    let polynomial = latex(&value.defining_polynomial().to_expr());
    let interval = value.isolating_interval();
    let lower = rational_latex(interval.lower());
    let upper = rational_latex(interval.upper());
    format!(r"\operatorname{{RootOf}}\left({polynomial}, \left({lower}, {upper}\right)\right)")
}

/// Isolate distinct real roots in increasing order for rational or exact real radical coefficients.
#[pyfunction]
fn real_roots(
    py: Python<'_>,
    poly_or_expr: &Bound<'_, PyAny>,
    var: &Bound<'_, PyAny>,
) -> PyResult<Vec<RealRoot>> {
    let variable = PyExpr::coerce_symbol(var)?;
    if poly_or_expr.is_instance_of::<PyPolynomial>() {
        let polynomial = read_polynomial(poly_or_expr, std::slice::from_ref(&variable))?;
        return py.detach(|| isolate_with_multiplicities(&polynomial, &variable));
    }
    let expression = super::coerce_equation(poly_or_expr)?;
    let roots = py
        .detach(|| real_roots_of_algebraic_expression(&expression, &variable))
        .map_err(symrs_error)?;
    Ok(roots
        .into_iter()
        .map(|(value, multiplicity)| RealRoot {
            value,
            multiplicity: Some(multiplicity),
        })
        .collect())
}

/// Solve a finite rational polynomial system, preserving the declared coordinate order.
/// Use method='auto' for all distinct points (including nonreduced systems),
/// method='rur' to require a radical ideal, or method='triangular' for the
/// supported triangular subclass.
#[pyfunction]
#[pyo3(signature = (polys, vars, *, method = "auto"))]
fn solve_real_system<'py>(
    py: Python<'py>,
    polys: &Bound<'_, PyAny>,
    vars: &Bound<'_, PyAny>,
    method: &str,
) -> PyResult<Vec<Bound<'py, PyTuple>>> {
    let solve = match method {
        "auto" => |polynomials: &[Polynomial], variables: &[Symbol]| {
            solve_distinct_real_polynomial_system(polynomials, variables)
                .map(|solution| solution.solutions().to_vec())
                .map_err(symrs_error)
        },
        "rur" => |polynomials: &[Polynomial], variables: &[Symbol]| {
            solve_real_polynomial_system_rur(polynomials, variables)
                .map(|solution| solution.solutions().to_vec())
                .map_err(symrs_error)
        },
        "triangular" => |polynomials: &[Polynomial], variables: &[Symbol]| {
            solve_real_polynomial_system(polynomials, variables)
                .map(|solution| solution.solutions().to_vec())
                .map_err(symrs_error)
        },
        _ => {
            return Err(PyValueError::new_err(
                "method must be 'auto', 'rur', or 'triangular'",
            ));
        }
    };
    if vars.is_instance_of::<PyString>() {
        return Err(PyTypeError::new_err(
            "vars must be an iterable of symbols, not a string",
        ));
    }
    let limits = GroebnerLimits::default();
    let mut variables = Vec::new();
    for variable in vars.try_iter()? {
        if variables.len() >= limits.max_variables {
            return Err(PyValueError::new_err("too many declared variables"));
        }
        variables.push(PyExpr::coerce_symbol(&variable?)?);
    }
    let mut polynomials = Vec::new();
    for polynomial in polys.try_iter()? {
        if polynomials.len() >= limits.max_generators {
            return Err(PyValueError::new_err("too many polynomial generators"));
        }
        polynomials.push(read_polynomial(&polynomial?, &variables)?);
    }
    let solutions = py.detach(|| solve(&polynomials, &variables))?;
    solutions
        .into_iter()
        .map(|tuple| {
            PyTuple::new(
                py,
                tuple.into_iter().map(|value| RealRoot {
                    value,
                    multiplicity: None,
                }),
            )
        })
        .collect()
}

/// Finds roots of an exact polynomial of degree 1–4, with multiplicities.
/// Pass an expression and variable, or pass coefficients in ascending degree order.
/// Returns None when the kernel does not support the degree or coefficient domain.
#[pyfunction]
#[pyo3(signature = (poly_or_coeffs, var = None))]
fn radical_roots(
    py: Python<'_>,
    poly_or_coeffs: &Bound<'_, PyAny>,
    var: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<Vec<(PyExpr, usize)>>> {
    let roots = if let Some(var) = var {
        let variable = PyExpr::coerce_symbol(var)?;
        let expression = PyExpr::coerce_expr(poly_or_coeffs)?;
        py.detach(|| roots_of_expression(&expression, &variable))?
    } else {
        if PyExpr::try_coerce_expr(poly_or_coeffs)?.is_some() {
            return Err(PyTypeError::new_err(
                "var is required for a polynomial expression",
            ));
        }
        let coefficients = poly_or_coeffs
            .try_iter()?
            .map(|value| PyExpr::coerce_expr(&value?))
            .collect::<PyResult<Vec<_>>>()?;
        py.detach(|| symrs::radical_roots(&coefficients))
    };
    Ok(roots.map(|roots| {
        roots
            .into_iter()
            .map(|(root, count)| (PyExpr::from_expr(root), count))
            .collect()
    }))
}

fn roots_of_expression(
    expression: &Expr,
    variable: &Symbol,
) -> PyResult<Option<Vec<(Expr, usize)>>> {
    use symrs::{PolynomialUtilityOutcome, coefficient_in_variable, polynomial_in_variable};

    let expression = &strip_symbol_declarations_for(expression, variable);

    let degree = match polynomial_in_variable(expression, variable) {
        PolynomialUtilityOutcome::Value(Some(degree @ 1..=4)) => degree,
        PolynomialUtilityOutcome::Value(_) | PolynomialUtilityOutcome::Unsupported(_) => {
            return Ok(None);
        }
        PolynomialUtilityOutcome::NotPolynomial => {
            return Err(PyValueError::new_err(format!(
                "expression is not a polynomial in {}",
                variable.name()
            )));
        }
    };
    let coefficients = (0..=degree)
        .map(
            |power| match coefficient_in_variable(expression, variable, power) {
                PolynomialUtilityOutcome::Value(coefficient) => coefficient,
                _ => unreachable!("polynomial validated before extracting coefficients"),
            },
        )
        .collect::<Vec<_>>();
    Ok(symrs::radical_roots(&coefficients))
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<RealRoot>()?;
    module.add_function(wrap_pyfunction!(real_roots, module)?)?;
    module.add_function(wrap_pyfunction!(radical_roots, module)?)?;
    module.add_function(wrap_pyfunction!(solve_real_system, module)?)?;
    Ok(())
}

fn isolate_with_multiplicities(polynomial: &Polynomial, var: &Symbol) -> PyResult<Vec<RealRoot>> {
    let roots = isolate_roots(polynomial).map_err(symrs_error)?;
    if roots.is_empty() {
        return Ok(Vec::new());
    }
    let limits = RealAlgebraicLimits::default();
    let factors = square_free_factorization(polynomial, var)
        .map_err(symrs_error)?
        .factors
        .into_iter()
        .map(|entry| {
            let factor = UniPolynomial::from_polynomial(&entry.factor, var, limits.max_degree)
                .map_err(|error| {
                    symrs_error(format!("square-free factor conversion failed: {error:?}"))
                })?;
            Ok((factor, entry.multiplicity))
        })
        .collect::<PyResult<Vec<_>>>()?;
    roots
        .into_iter()
        .map(|value| {
            let interval = value.isolating_interval();
            // The interval contains one simple root of the product. Only its
            // square-free component changes sign across the endpoints.
            let multiplicity = factors
                .iter()
                .find(|(factor, _)| {
                    factor.evaluate(interval.lower()).is_negative()
                        != factor.evaluate(interval.upper()).is_negative()
                })
                .map(|(_, multiplicity)| *multiplicity)
                .ok_or_else(|| {
                    PyRuntimeError::new_err("no square-free factor for isolated root")
                })?;
            Ok(RealRoot {
                value,
                multiplicity: Some(multiplicity),
            })
        })
        .collect()
}

fn approximate(value: &RealAlgebraic, digits: u32) -> Result<BigRational, RealAlgebraicError> {
    if value.is_zero() {
        return Ok(BigRational::zero());
    }
    let limits = RealAlgebraicLimits::default();
    let mut root = value.clone();
    let tolerance = BigRational::new(1.into(), BigInt::from(10).pow(digits + 2));
    for step in 0..=limits.max_refinements {
        let interval = root.isolating_interval();
        let (lower, upper) = (interval.lower(), interval.upper());
        if !lower.is_zero() && lower.is_positive() == upper.is_positive() {
            let minimum_magnitude = lower.abs().min(upper.abs());
            if upper - lower <= minimum_magnitude * &tolerance {
                return Ok((lower + upper) / BigInt::from(2));
            }
        }
        if step == limits.max_refinements {
            break;
        }
        root.refine_with_limits(limits)?;
    }
    Err(RealAlgebraicError::ResourceLimit {
        resource: RealAlgebraicResource::Refinements,
        limit: limits.max_refinements as u64,
    })
}

fn read_polynomial(value: &Bound<'_, PyAny>, variables: &[Symbol]) -> PyResult<Polynomial> {
    if let Ok(polynomial) = value.cast::<PyPolynomial>() {
        let polynomial = polynomial.borrow();
        check_polynomial_input(&polynomial.inner, variables)?;
        return Ok(polynomial.inner.clone());
    }
    let expression = super::coerce_equation(value)?;
    value.py().detach(|| {
        let budget = PolynomialInputBudget::new(variables);
        budget.bound(&expression, 0, &mut 0)?;
        let polynomial = Polynomial::from_expr(&expression).map_err(symrs_error)?;
        check_polynomial_input(&polynomial, variables)?;
        Ok(polynomial)
    })
}

fn check_polynomial_input(polynomial: &Polynomial, vars: &[Symbol]) -> PyResult<()> {
    if let Some(var) = polynomial
        .variables()
        .iter()
        .find(|var| !vars.contains(var))
    {
        return Err(PyValueError::new_err(format!(
            "polynomial uses undeclared variable {}",
            var.name()
        )));
    }
    if polynomial.term_count() > GroebnerLimits::default().max_terms_per_polynomial {
        return Err(PyValueError::new_err(
            "polynomial input exceeds the term limit",
        ));
    }
    Ok(())
}

struct PolynomialInputBudget<'a> {
    variables: &'a [Symbol],
    algebraic_limits: RealAlgebraicLimits,
}

impl<'a> PolynomialInputBudget<'a> {
    fn new(variables: &'a [Symbol]) -> Self {
        Self {
            variables,
            algebraic_limits: RealAlgebraicLimits::default(),
        }
    }

    // Polynomial::from_expr expands products and powers before the solver sees them.
    // Bound the expression walk and estimate the expansion size first.
    fn bound(&self, expr: &Expr, depth: usize, visited: &mut usize) -> PyResult<(usize, usize)> {
        *visited += 1;
        let max_terms = self.algebraic_limits.groebner.max_terms_per_polynomial;
        if depth > 128 || *visited > max_terms {
            return Err(PyValueError::new_err(
                "polynomial expression exceeds the input size limit",
            ));
        }
        let (degree, terms) = match expr.view() {
            ExprView::Rational(rational) => {
                if rational.numer().bits().max(rational.denom().bits())
                    > self.algebraic_limits.max_coefficient_bits
                {
                    return Err(PyValueError::new_err(
                        "polynomial coefficient exceeds the bit limit",
                    ));
                }
                (0, 1)
            }
            ExprView::Symbol(var) => {
                if !self.variables.contains(var) {
                    return Err(PyValueError::new_err(format!(
                        "polynomial uses undeclared variable {}",
                        var.name()
                    )));
                }
                (1, 1)
            }
            ExprView::Add(children) => {
                let mut degree = 0;
                let mut terms = 0usize;
                for child in children {
                    let (child_degree, child_terms) = self.bound(child, depth + 1, visited)?;
                    degree = degree.max(child_degree);
                    terms = terms.saturating_add(child_terms);
                }
                (degree, terms)
            }
            ExprView::Mul(children) => {
                let mut degree = 0usize;
                let mut terms = 1usize;
                for child in children {
                    let (child_degree, child_terms) = self.bound(child, depth + 1, visited)?;
                    degree = degree.saturating_add(child_degree);
                    terms = terms.saturating_mul(child_terms);
                }
                (degree, terms)
            }
            ExprView::Pow { base, exponent } => {
                let exponent = exponent.to_u32().ok_or_else(|| {
                    PyValueError::new_err("polynomial powers must have a nonnegative u32 exponent")
                })?;
                let (degree, terms) = self.bound(base, depth + 1, visited)?;
                (
                    degree.saturating_mul(exponent as usize),
                    terms.saturating_pow(exponent),
                )
            }
            _ => {
                return Err(PyValueError::new_err(
                    "expected a polynomial over the rationals",
                ));
            }
        };
        if degree > self.algebraic_limits.max_degree {
            return Err(PyValueError::new_err(
                "polynomial input exceeds the degree limit",
            ));
        }
        let terms = if self.variables.len() <= 1 {
            terms.min(degree + 1)
        } else {
            terms
        };
        if terms > max_terms {
            return Err(PyValueError::new_err(
                "polynomial expansion exceeds the term limit",
            ));
        }
        Ok((degree, terms))
    }
}
