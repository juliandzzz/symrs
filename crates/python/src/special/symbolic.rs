//! Exact real special functions and symbolic complex projections.

use std::collections::HashSet;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, ToPrimitive, Zero};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyModule, PyTuple};
use symrs::math::{self, SpecialFunctionRequest};
use symrs::simplification::{complex_conjugate, complex_im, complex_re};
use symrs::{Assumptions, ExactConstant, Expr, ExprView, Symbol, free_symbols, substitute};

use crate::core::PyExpr;
use crate::core::assumptions::{
    PyAssumptions, bridge_complex_heads, canonical_complex_heads, kernel_assumptions,
    preserve_source_conditions,
};
use crate::support::symrs_error;

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("I", PyExpr::from_expr(imaginary_unit()))?;
    module.add_function(wrap_pyfunction!(re, module)?)?;
    module.add_function(wrap_pyfunction!(im, module)?)?;
    module.add_function(wrap_pyfunction!(conjugate, module)?)?;
    module.add_function(wrap_pyfunction!(abs, module)?)?;
    module.add_function(wrap_pyfunction!(min_expr, module)?)?;
    module.add_function(wrap_pyfunction!(max_expr, module)?)?;
    module.add_function(wrap_pyfunction!(gamma, module)?)?;
    module.add_function(wrap_pyfunction!(log_gamma, module)?)?;
    module.add_function(wrap_pyfunction!(upper_gamma, module)?)?;
    module.add_function(wrap_pyfunction!(digamma, module)?)?;
    module.add_function(wrap_pyfunction!(polygamma, module)?)?;
    module.add_function(wrap_pyfunction!(zeta, module)?)?;
    module.add_function(wrap_pyfunction!(hurwitz_zeta, module)?)?;
    module.add_function(wrap_pyfunction!(erf, module)?)?;
    module.add_function(wrap_pyfunction!(erfc, module)?)?;
    module.add_function(wrap_pyfunction!(besselj, module)?)?;
    module.add_function(wrap_pyfunction!(bessely, module)?)?;
    module.add_function(wrap_pyfunction!(besseli, module)?)?;
    module.add_function(wrap_pyfunction!(besselk, module)?)?;
    module.add_function(wrap_pyfunction!(polylog, module)?)?;
    module.add_function(wrap_pyfunction!(product_log, module)?)?;
    module.add_function(wrap_pyfunction!(fresnel_s, module)?)?;
    module.add_function(wrap_pyfunction!(fresnel_c, module)?)?;
    module.add_function(wrap_pyfunction!(exp_integral_ei, module)?)?;
    module.add_function(wrap_pyfunction!(sin_integral, module)?)?;
    module.add_function(wrap_pyfunction!(cos_integral, module)?)?;
    module.add_function(wrap_pyfunction!(sinh_integral, module)?)?;
    module.add_function(wrap_pyfunction!(cosh_integral, module)?)?;
    module.add_function(wrap_pyfunction!(exp_integral_e, module)?)?;
    module.add_function(wrap_pyfunction!(log_integral, module)?)?;
    module.add_function(wrap_pyfunction!(elliptic_k, module)?)?;
    module.add_function(wrap_pyfunction!(elliptic_e, module)?)?;
    module.add_function(wrap_pyfunction!(elliptic_f, module)?)?;
    module.add_function(wrap_pyfunction!(elliptic_pi, module)?)?;
    module.add_function(wrap_pyfunction!(appell_f1, module)?)?;
    module.add_function(wrap_pyfunction!(acot, module)?)?;
    module.add_function(wrap_pyfunction!(asec, module)?)?;
    module.add_function(wrap_pyfunction!(acsc, module)?)?;
    module.add_function(wrap_pyfunction!(acoth, module)?)?;
    module.add_function(wrap_pyfunction!(asech, module)?)?;
    module.add_function(wrap_pyfunction!(acsch, module)?)?;
    module.add_function(wrap_pyfunction!(legendre_p, module)?)?;
    module.add_function(wrap_pyfunction!(gegenbauer_c, module)?)?;
    module.add_function(wrap_pyfunction!(jacobi_p, module)?)?;
    module.add_function(wrap_pyfunction!(wigner_d, module)?)?;
    module.add_function(wrap_pyfunction!(chebyshev_t, module)?)?;
    module.add_function(wrap_pyfunction!(chebyshev_u, module)?)?;
    module.add_function(wrap_pyfunction!(hermite_h, module)?)?;
    module.add_function(wrap_pyfunction!(hermite_he, module)?)?;
    module.add_function(wrap_pyfunction!(laguerre_l, module)?)?;
    module.add_function(wrap_pyfunction!(associated_laguerre, module)?)?;
    module.add_function(wrap_pyfunction!(hyper, module)?)?;
    Ok(())
}

fn imaginary_unit() -> Expr {
    Expr::exact_constant(ExactConstant::ImaginaryUnit)
}

pub(crate) fn project_complex_expression(
    expression: &Bound<'_, PyAny>,
    assumptions: Option<&PyAssumptions>,
    project: fn(&Expr, Option<&Assumptions>) -> Expr,
) -> PyResult<PyExpr> {
    let source = PyExpr::coerce_expr(expression)?;
    let facts = kernel_assumptions(assumptions, [&source])?;
    let normalized = canonical_complex_heads(&source)?;
    let result = project(&normalized, Some(&facts));
    let result = bridge_complex_heads(&result)?;
    Ok(PyExpr::from_expr(preserve_source_conditions(
        &source, result,
    )))
}

/// Real part under optional caller facts and declared symbol assumptions.
#[pyfunction]
#[pyo3(signature = (argument, assumptions = None))]
fn re(argument: &Bound<'_, PyAny>, assumptions: Option<&PyAssumptions>) -> PyResult<PyExpr> {
    project_complex_expression(argument, assumptions, complex_re)
}

/// Imaginary part under optional caller facts and declared symbol assumptions.
#[pyfunction]
#[pyo3(signature = (argument, assumptions = None))]
fn im(argument: &Bound<'_, PyAny>, assumptions: Option<&PyAssumptions>) -> PyResult<PyExpr> {
    project_complex_expression(argument, assumptions, complex_im)
}

/// Complex conjugate under optional caller facts and declared symbol assumptions.
#[pyfunction]
#[pyo3(signature = (argument, assumptions = None))]
fn conjugate(argument: &Bound<'_, PyAny>, assumptions: Option<&PyAssumptions>) -> PyResult<PyExpr> {
    project_complex_expression(argument, assumptions, complex_conjugate)
}

fn is_imaginary_unit(expression: &Expr) -> bool {
    matches!(expression.view(), ExprView::Function { function, args }
        if function.name() == ExactConstant::ImaginaryUnit.name() && args.is_empty())
}

/// Complex magnitude, exact on rational inputs and the imaginary unit.
#[pyfunction]
fn abs(argument: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    let argument = PyExpr::coerce_expr(argument)?;
    let result = if let Some(value) = argument.as_rational() {
        Expr::from_rational(value.abs()).map_err(symrs_error)?
    } else if is_imaginary_unit(&argument) {
        Expr::integer(1)
    } else {
        Expr::apply("Abs", [argument.clone()])
    };
    Ok(PyExpr::from_expr(result.with_conditions(
        argument.domain_conditions().iter().cloned(),
    )))
}

/// Exact real minimum of one or more expressions.
#[pyfunction(name = "Min")]
#[pyo3(signature = (*args))]
fn min_expr(args: &Bound<'_, PyTuple>) -> PyResult<PyExpr> {
    extremum_expr("Min", args, false)
}

/// Exact real maximum of one or more expressions.
#[pyfunction(name = "Max")]
#[pyo3(signature = (*args))]
fn max_expr(args: &Bound<'_, PyTuple>) -> PyResult<PyExpr> {
    extremum_expr("Max", args, true)
}

fn extremum_expr(head: &str, args: &Bound<'_, PyTuple>, is_max: bool) -> PyResult<PyExpr> {
    if args.is_empty() {
        return Err(PyValueError::new_err(format!(
            "{head} requires at least one argument"
        )));
    }
    let mut seen = HashSet::with_capacity(args.len());
    let mut flattened = Vec::with_capacity(args.len());
    let mut conditions = Vec::new();
    for item in args.iter() {
        let expr = PyExpr::coerce_expr(&item)?;
        conditions.extend(expr.domain_conditions().iter().cloned());
        let bare = expr.without_conditions();
        if let ExprView::Function {
            function,
            args: inner,
        } = bare.view()
            && function.name() == head
        {
            for child in inner {
                if seen.insert(child.clone()) {
                    flattened.push(child.clone());
                }
            }
        } else if seen.insert(bare.clone()) {
            flattened.push(bare);
        }
    }
    let mut best_rational: Option<BigRational> = None;
    let mut symbolic = Vec::new();
    for item in flattened {
        if let Some(value) = item.as_rational() {
            best_rational = Some(match best_rational {
                None => value.clone(),
                Some(current) => {
                    if is_max {
                        current.max(value.clone())
                    } else {
                        current.min(value.clone())
                    }
                }
            });
        } else {
            symbolic.push(item);
        }
    }
    if let Some(value) = best_rational {
        symbolic.insert(0, Expr::from_normalized_rational(value));
    }
    let result = if symbolic.len() == 1 {
        symbolic.pop().expect("checked non-empty")
    } else {
        Expr::apply(head, symbolic)
    };
    Ok(PyExpr::from_expr(result.with_conditions(conditions)))
}

/// Construct real Gamma, normalizing supported integers and half-integers exactly.
#[pyfunction]
fn gamma(argument: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    let argument = PyExpr::coerce_expr(argument)?;
    let Some(half_integer) = argument
        .as_rational()
        .filter(|value| value.denom() == &2.into())
    else {
        return normalized(SpecialFunctionRequest::Gamma(argument)).map(PyExpr::from_expr);
    };

    // The Rust half-integer normalizer emits a legacy pi symbol. Translate only
    // its generated value, leaving every caller-owned domain condition intact.
    let bare_argument = Expr::from_normalized_rational(half_integer.clone());
    let value = normalized(SpecialFunctionRequest::Gamma(bare_argument))?;
    let pi = Expr::exact_constant(ExactConstant::Pi);
    let replacement = [(Expr::symbol("pi"), pi)].into_iter().collect();
    let value = substitute(&value, &replacement).map_err(symrs_error)?;
    Ok(PyExpr::from_expr(value.with_conditions(
        argument.domain_conditions().iter().cloned(),
    )))
}

/// Constructs real LogGamma on the positive real axis.
#[pyfunction]
fn log_gamma(z: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    let z = PyExpr::coerce_expr(z)?;
    Ok(PyExpr::from_expr(math::log_gamma(z)))
}

/// Constructs the real upper incomplete gamma Γ(a, z) for z > 0.
#[pyfunction]
fn upper_gamma(a: &Bound<'_, PyAny>, z: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    let a = PyExpr::coerce_expr(a)?;
    let z = PyExpr::coerce_expr(z)?;
    Ok(PyExpr::from_expr(math::upper_incomplete_gamma(a, z)))
}

/// Construct the exact real Digamma head.
#[pyfunction]
fn digamma(argument: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    math::digamma(&PyExpr::coerce_expr(argument)?)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Construct real PolyGamma, reducing exact positive integer and half-integer values.
#[pyfunction]
fn polygamma(order: i32, argument: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    if order == 0 {
        return digamma(argument);
    }
    math::polygamma(order, PyExpr::coerce_expr(argument)?)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Construct Riemann zeta at an integer order, with bounded exact evaluation.
#[pyfunction]
fn zeta(order: i32) -> PyResult<PyExpr> {
    normalized(SpecialFunctionRequest::Zeta(order)).map(PyExpr::from_expr)
}

/// Constructs real Hurwitz zeta ζ(s, a) for a > 0 and s ≠ 1.
#[pyfunction]
fn hurwitz_zeta(s: &Bound<'_, PyAny>, a: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    let s = PyExpr::coerce_expr(s)?;
    let a = PyExpr::coerce_expr(a)?;
    Ok(PyExpr::from_expr(math::hurwitz_zeta(s, a)))
}

/// Construct the exact real error function.
#[pyfunction]
fn erf(argument: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    if let Some(sign) = signed_infinity(argument)? {
        return Ok(PyExpr::from_expr(Expr::integer(sign)));
    }
    Ok(PyExpr::from_expr(math::erf(PyExpr::coerce_expr(argument)?)))
}

/// Recognizes the documented Python `_Infinity` sentinel and returns its sign.
///
/// The sentinel is deliberately not an expression node, so only the endpoint
/// values that are finite are accepted here.
fn signed_infinity(value: &Bound<'_, PyAny>) -> PyResult<Option<i32>> {
    if value.is_instance_of::<PyExpr>() {
        return Ok(None);
    }
    if value.get_type().name()?.extract::<String>()? != "_Infinity" {
        return Ok(None);
    }
    let negative: bool = value.getattr("negative")?.extract()?;
    Ok(Some(if negative { -1 } else { 1 }))
}

/// Construct the exact complementary error-function head.
#[pyfunction]
fn erfc(argument: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    Ok(PyExpr::from_expr(math::erfc(PyExpr::coerce_expr(
        argument,
    )?)))
}

/// Constructs a real Bessel J value with exact integer or half-integer order.
///
/// Integer orders use the bounded integer-order head. The exact half-integers
/// ±1/2 use their elementary square-root normalization on x > 0.
#[pyfunction]
fn besselj(order: &Bound<'_, PyAny>, argument: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    ordered_special(order, argument, bessel_j_value)
}

fn bessel_j_value(order: Expr, argument: Expr) -> PyResult<Expr> {
    let Some(exact_order) = order.as_rational() else {
        return Err(PyValueError::new_err(
            "Bessel order must be an exact integer or half-integer",
        ));
    };
    if exact_order.denom().is_one() {
        let Some(integer) = exact_order.numer().to_i32() else {
            return Err(PyValueError::new_err(
                "Bessel order exceeds the supported 32-bit integer range",
            ));
        };
        return math::bessel_j(integer, argument).map_err(symrs_error);
    }
    math::special::bessel_hypergeometric::bessel_j_half_integer(exact_order, argument)
        .map_err(symrs_error)
}

/// Construct integer-order Bessel Y on the positive real line.
#[pyfunction]
fn bessely(order: i32, argument: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    math::bessel_y(order, PyExpr::coerce_expr(argument)?)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Construct integer-order modified Bessel I on the real line.
#[pyfunction]
fn besseli(order: i32, argument: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    math::bessel_i(order, PyExpr::coerce_expr(argument)?)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Construct integer-order modified Bessel K on the positive real line.
#[pyfunction]
fn besselk(order: i32, argument: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    math::bessel_k(order, PyExpr::coerce_expr(argument)?)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Construct an exact polylogarithm, including supported symbolic orders.
#[pyfunction]
fn polylog(order: &Bound<'_, PyAny>, argument: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    ordered_special(order, argument, |order, argument| {
        math::polylog_with_order(order, argument).map_err(symrs_error)
    })
}

fn ordered_special(
    order: &Bound<'_, PyAny>,
    argument: &Bound<'_, PyAny>,
    evaluate: impl FnOnce(Expr, Expr) -> PyResult<Expr>,
) -> PyResult<PyExpr> {
    let order = PyExpr::coerce_expr(order)?;
    let argument = PyExpr::coerce_expr(argument)?;
    let value = evaluate(order.clone(), argument.clone())?;
    let conditions = order
        .domain_conditions()
        .iter()
        .chain(argument.domain_conditions())
        .cloned();
    Ok(PyExpr::from_expr(value.with_conditions(conditions)))
}

/// Constructs principal real Lambert W when branch is omitted or zero.
/// Other integer branches are represented symbolically without domain validation
/// or numerical evaluation. Principal numerical evaluation uses binary64;
/// `to_float` supports up to 16 decimal digits.
#[pyfunction]
#[pyo3(signature = (z, branch = None))]
fn product_log(z: &Bound<'_, PyAny>, branch: Option<BigInt>) -> PyResult<PyExpr> {
    let z = PyExpr::coerce_expr(z)?;
    if let Some(branch) = branch.filter(|branch| !branch.is_zero()) {
        return Ok(PyExpr::from_expr(Expr::apply(
            "ProductLog",
            [Expr::integer(branch), z],
        )));
    }
    math::product_log(z)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Constructs the real Fresnel sine integral.
#[pyfunction]
fn fresnel_s(z: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    let z = PyExpr::coerce_expr(z)?;
    Ok(PyExpr::from_expr(math::fresnel_s(z)))
}

/// Constructs the real Fresnel cosine integral.
#[pyfunction]
fn fresnel_c(z: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    let z = PyExpr::coerce_expr(z)?;
    Ok(PyExpr::from_expr(math::fresnel_c(z)))
}

/// Constructs the real exponential integral Ei(z) for z ≠ 0.
#[pyfunction]
fn exp_integral_ei(z: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    let z = PyExpr::coerce_expr(z)?;
    Ok(PyExpr::from_expr(math::exp_integral_ei(z)))
}

/// Constructs the real sine integral.
#[pyfunction]
fn sin_integral(z: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    let z = PyExpr::coerce_expr(z)?;
    Ok(PyExpr::from_expr(math::sin_integral(z)))
}

/// Constructs the real cosine integral for z > 0.
#[pyfunction]
fn cos_integral(z: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    let z = PyExpr::coerce_expr(z)?;
    Ok(PyExpr::from_expr(math::cos_integral(z)))
}

/// Constructs the real hyperbolic sine integral.
#[pyfunction]
fn sinh_integral(z: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    let z = PyExpr::coerce_expr(z)?;
    Ok(PyExpr::from_expr(math::sinh_integral(z)))
}

/// Constructs the real hyperbolic cosine integral for z > 0.
#[pyfunction]
fn cosh_integral(z: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    let z = PyExpr::coerce_expr(z)?;
    Ok(PyExpr::from_expr(math::cosh_integral(z)))
}

/// Constructs the generalized real exponential integral Eₙ(z) for z > 0.
/// Numerical evaluation uses binary64 and requires a nonnegative integer order.
/// `to_float` supports up to 16 decimal digits.
#[pyfunction]
fn exp_integral_e(n: &Bound<'_, PyAny>, z: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    let n = PyExpr::coerce_expr(n)?;
    let z = PyExpr::coerce_expr(z)?;
    Ok(PyExpr::from_expr(math::exp_integral_e(n, z)))
}

/// Constructs the real logarithmic integral for z > 0, z ≠ 1.
#[pyfunction]
fn log_integral(z: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    math::log_integral(PyExpr::coerce_expr(z)?)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Complete elliptic integral of the first kind in the real parameter m.
///
/// Negative rational parameters use the real K(m) = K(m/(m-1))/sqrt(1-m)
/// identity; parameters at or above one remain outside the real domain.
#[pyfunction]
fn elliptic_k(m: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    math::special::elliptic::complete_elliptic_k(PyExpr::coerce_expr(m)?)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Complete elliptic integral of the second kind, with real parameter 0 <= m < 1.
#[pyfunction]
fn elliptic_e(m: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    math::elliptic_e(&[half_pi(), elliptic_modulus(m)?])
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Constructs the incomplete elliptic integral of the first kind in parameter m, not modulus k.
#[pyfunction]
fn elliptic_f(phi: &Bound<'_, PyAny>, m: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    rubi("EllipticF", [phi, m])
}

/// Constructs the incomplete elliptic integral of the third kind in parameter m.
#[pyfunction]
fn elliptic_pi(
    n: &Bound<'_, PyAny>,
    phi: &Bound<'_, PyAny>,
    m: &Bound<'_, PyAny>,
) -> PyResult<PyExpr> {
    rubi("EllipticPi", [n, phi, m])
}

/// Constructs Appell F₁(a; b₁, b₂; c; x, y) on its double-series domain.
#[pyfunction]
fn appell_f1(
    a: &Bound<'_, PyAny>,
    b1: &Bound<'_, PyAny>,
    b2: &Bound<'_, PyAny>,
    c: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
) -> PyResult<PyExpr> {
    math::appell_f1(&[
        PyExpr::coerce_expr(a)?,
        PyExpr::coerce_expr(b1)?,
        PyExpr::coerce_expr(b2)?,
        PyExpr::coerce_expr(c)?,
        PyExpr::coerce_expr(x)?,
        PyExpr::coerce_expr(y)?,
    ])
    .map(PyExpr::from_expr)
    .map_err(symrs_error)
}

/// Constructs the principal real arccotangent.
#[pyfunction]
fn acot(z: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    rubi("ArcCot", [z])
}

/// Constructs the principal real arcsecant.
#[pyfunction]
fn asec(z: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    rubi("ArcSec", [z])
}

/// Constructs the principal real arccosecant.
#[pyfunction]
fn acsc(z: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    rubi("ArcCsc", [z])
}

/// Constructs the principal real inverse hyperbolic cotangent.
#[pyfunction]
fn acoth(z: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    rubi("ArcCoth", [z])
}

/// Constructs the principal real inverse hyperbolic secant.
#[pyfunction]
fn asech(z: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    rubi("ArcSech", [z])
}

/// Constructs the principal real inverse hyperbolic cosecant.
#[pyfunction]
fn acsch(z: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    rubi("ArcCsch", [z])
}

/// Constructs an exact Legendre value, including a symbolic degree at x = 1.
#[pyfunction]
fn legendre_p(degree: &Bound<'_, PyAny>, argument: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    let py = argument.py();
    let degree = PyExpr::coerce_expr(degree)?;
    let argument = PyExpr::coerce_expr(argument)?;
    py.detach(|| math::special::orthogonal_polynomials::legendre_p_value(&degree, argument))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Evaluate C_n^lam(x) with exact, possibly symbolic, inputs.
#[pyfunction]
fn gegenbauer_c(n: usize, lam: &Bound<'_, PyAny>, x: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    let py = x.py();
    let lam = PyExpr::coerce_expr(lam)?;
    let x = PyExpr::coerce_expr(x)?;
    py.detach(|| math::special::gegenbauer_c(n, &lam, &x))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Evaluate P_n^(alpha,beta)(x) with exact, possibly symbolic, inputs.
#[pyfunction]
fn jacobi_p(
    n: usize,
    alpha: &Bound<'_, PyAny>,
    beta: &Bound<'_, PyAny>,
    x: &Bound<'_, PyAny>,
) -> PyResult<PyExpr> {
    let py = x.py();
    let alpha = PyExpr::coerce_expr(alpha)?;
    let beta = PyExpr::coerce_expr(beta)?;
    let x = PyExpr::coerce_expr(x)?;
    py.detach(|| math::special::jacobi_p(n, &alpha, &beta, &x))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Evaluate <j,m′|exp(-i beta J_y)|j,m> using doubled integer spin and projections.
#[pyfunction]
fn wigner_d(
    twice_j: i64,
    twice_m_prime: i64,
    twice_m: i64,
    beta: &Bound<'_, PyAny>,
) -> PyResult<PyExpr> {
    let py = beta.py();
    let beta = PyExpr::coerce_expr(beta)?;
    py.detach(|| math::special::wigner_d(twice_j, twice_m_prime, twice_m, &beta))
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

/// Construct a Chebyshev polynomial of the first kind at an exact argument.
#[pyfunction]
fn chebyshev_t(degree: usize, argument: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    polynomial_at(degree, argument, math::chebyshev_t_polynomial)
}

/// Construct a Chebyshev polynomial of the second kind at an exact argument.
#[pyfunction]
fn chebyshev_u(degree: usize, argument: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    polynomial_at(degree, argument, math::chebyshev_u_polynomial)
}

/// Construct a physicists' Hermite polynomial at an exact argument.
#[pyfunction]
fn hermite_h(degree: usize, argument: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    polynomial_at(degree, argument, math::hermite_h_polynomial)
}

/// Construct a probabilists' Hermite polynomial at an exact argument.
#[pyfunction]
fn hermite_he(degree: usize, argument: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    polynomial_at(degree, argument, math::hermite_he_polynomial)
}

/// Construct an ordinary Laguerre polynomial at an exact argument.
#[pyfunction]
fn laguerre_l(degree: usize, argument: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    polynomial_at(degree, argument, math::laguerre_l_polynomial)
}

/// Construct an associated Laguerre polynomial L_degree^(alpha) at an exact argument.
///
/// `alpha` may be symbolic. The generated polynomial is built in a fresh
/// variable so a symbolic `alpha` cannot be captured by the argument substitution.
#[pyfunction]
fn associated_laguerre(
    degree: usize,
    alpha: &Bound<'_, PyAny>,
    argument: &Bound<'_, PyAny>,
) -> PyResult<PyExpr> {
    let alpha = PyExpr::coerce_expr(alpha)?;
    let py = argument.py();
    let argument = PyExpr::coerce_expr(argument)?;
    py.detach(|| {
        let variable = Symbol::new(fresh_variable_name(&alpha));
        let polynomial =
            math::associated_laguerre_polynomial(degree, &alpha, &variable).map_err(symrs_error)?;
        evaluate_polynomial(polynomial, &variable, &argument)
    })
}

/// Construct the guarded generalized hypergeometric pFq power-series head.
#[pyfunction]
fn hyper(
    upper: &Bound<'_, PyAny>,
    lower: &Bound<'_, PyAny>,
    argument: &Bound<'_, PyAny>,
) -> PyResult<PyExpr> {
    let upper = hyper_parameters(upper, math::HypergeometricResource::UpperParameters)?;
    let lower = hyper_parameters(lower, math::HypergeometricResource::LowerParameters)?;
    math::hypergeometric_pfq(&upper, &lower, PyExpr::coerce_expr(argument)?)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

fn rubi<const N: usize>(name: &str, args: [&Bound<'_, PyAny>; N]) -> PyResult<PyExpr> {
    let args = args
        .into_iter()
        .map(PyExpr::coerce_expr)
        .collect::<PyResult<_>>()?;
    math::rubi_function(name, args)
        .map(PyExpr::from_expr)
        .map_err(symrs_error)
}

fn polynomial_at(
    degree: usize,
    argument: &Bound<'_, PyAny>,
    build: impl FnOnce(usize, &Symbol) -> Result<Expr, math::OrthogonalPolynomialError> + Send,
) -> PyResult<PyExpr> {
    let py = argument.py();
    let argument = PyExpr::coerce_expr(argument)?;
    py.detach(|| {
        let variable = Symbol::new("x");
        let polynomial = build(degree, &variable).map_err(symrs_error)?;
        evaluate_polynomial(polynomial, &variable, &argument)
    })
}

fn evaluate_polynomial(polynomial: Expr, variable: &Symbol, argument: &Expr) -> PyResult<PyExpr> {
    let bindings = [(Expr::symbol(variable.name()), argument.clone())]
        .into_iter()
        .collect();
    let result = substitute(&polynomial, &bindings).map_err(symrs_error)?;
    Ok(PyExpr::from_expr(result.with_conditions(
        argument.domain_conditions().iter().cloned(),
    )))
}

/// Picks a variable name that does not occur in `alpha`, preserving it under substitution.
fn fresh_variable_name(alpha: &Expr) -> String {
    let occupied = free_symbols(alpha);
    let mut name = String::from("x");
    while occupied.iter().any(|symbol| symbol.name() == name) {
        name.push('_');
    }
    name
}

fn normalized(request: SpecialFunctionRequest) -> PyResult<Expr> {
    math::normalize_special_function(request).map_err(symrs_error)
}

fn half() -> BigRational {
    BigRational::new(BigInt::from(1), BigInt::from(2))
}

fn half_pi() -> Expr {
    let half = Expr::from_rational(half()).expect("1/2 is a valid exact rational");
    Expr::mul([half, Expr::exact_constant(ExactConstant::Pi)])
}

fn elliptic_modulus(parameter: &Bound<'_, PyAny>) -> PyResult<Expr> {
    let parameter = PyExpr::coerce_expr(parameter)?;
    if parameter
        .as_rational()
        .is_some_and(|value| value >= &BigRational::from_integer(1.into()))
    {
        return Err(symrs_error(
            "complete real elliptic integral requires parameter 0 <= m < 1",
        ));
    }
    Expr::pow_rational(parameter, half()).map_err(symrs_error)
}

fn hyper_parameters(
    values: &Bound<'_, PyAny>,
    resource: math::HypergeometricResource,
) -> PyResult<Vec<Expr>> {
    let limit = math::MAX_HYPERGEOMETRIC_PARAMETER_COUNT;
    let mut parameters = Vec::new();
    for value in values.try_iter()? {
        let value = value?;
        if parameters.len() == limit {
            return Err(symrs_error(math::HypergeometricError::ResourceLimit {
                resource,
                limit,
            }));
        }
        parameters.push(PyExpr::coerce_expr(&value)?);
    }
    Ok(parameters)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordered_special_functions_retain_both_input_guards() {
        Python::initialize();
        Python::attach(|py| {
            let x = symrs::DomainCondition::NonZero(Expr::symbol("x"));
            let y = symrs::DomainCondition::NonZero(Expr::symbol("y"));
            let zero = Expr::integer(0).with_domain_condition(y.clone());
            let argument = Py::new(py, PyExpr::from_expr(zero)).unwrap();
            for value in [Expr::integer(1), Expr::rational(1, 2).unwrap()] {
                let order = PyExpr::from_expr(value.with_domain_condition(x.clone()));
                let order = Py::new(py, order).unwrap();
                let order = order.bind(py).as_any();
                let argument = argument.bind(py).as_any();
                for result in [besselj(order, argument), polylog(order, argument)] {
                    let result = result.unwrap();
                    assert!(result.inner.domain_conditions().contains(&x));
                    assert!(result.inner.domain_conditions().contains(&y));
                }
            }
            let one = Expr::integer(1).with_domain_condition(y.clone());
            let argument = Py::new(py, PyExpr::from_expr(one)).unwrap();
            let argument = argument.bind(py).as_any();
            for result in [
                besseli(1, argument),
                bessely(1, argument),
                besselk(1, argument),
            ] {
                assert!(result.unwrap().inner.domain_conditions().contains(&y));
            }
        });
    }

    /// Builds the documented Python `_Infinity` sentinel: an object whose only
    /// payload is the `negative` flag that `signed_infinity` reads.
    fn infinity_class(py: Python<'_>) -> Bound<'_, PyAny> {
        PyModule::from_code(
            py,
            c"_Infinity = type('_Infinity', (), {'__init__': lambda self, negative: setattr(self, 'negative', negative)})",
            c"special_sentinel.py",
            c"special_sentinel",
        )
        .unwrap()
        .getattr("_Infinity")
        .unwrap()
    }

    #[test]
    fn erf_resolves_signed_infinity_endpoints_and_zero() {
        Python::initialize();
        Python::attach(|py| {
            let infinity = infinity_class(py);
            let positive = infinity.call1((false,)).unwrap();
            let negative = infinity.call1((true,)).unwrap();
            let zero = 0i32.into_pyobject(py).unwrap().into_any();
            for (argument, expected) in [(&positive, 1), (&negative, -1), (&zero, 0)] {
                assert_eq!(erf(argument).unwrap().inner, Expr::integer(expected));
            }
        });
    }
}
