//! Bounded real Newton iteration using native differentiation and evaluation.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::Zero;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use symrs::{
    BinaryPrecision, Expr, HighPrecisionReal, MAX_BINARY_PRECISION_BITS, Polynomial, Symbol,
    differentiate, evaluate_real,
};

use crate::core::PyExpr;

const MAX_ITERATIONS: i64 = 10_000;
// Exactly represents every finite f64 start and iterate, including subnormals.
const WORK_PRECISION_BITS: u32 = f64::MANTISSA_DIGITS + f64::MIN_EXP.unsigned_abs();

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(nsolve, module)?)
}

/// Find a real root of an expression equal to zero or an Eq by Newton iteration from x0.
///
/// Uses the native real evaluator at a fixed precision that can represent
/// every finite binary64 input exactly. Binary64-only special functions are
/// not supported. Convergence requires both |expr| <= tol and
/// |Newton correction| <= tol * max(1, |x|), compared at working precision.
/// A zero residual is rechecked at increasing precision before the iteration
/// accepts it as a root, so a nonzero value rounded to zero by fixed-point
/// underflow cannot terminate the iteration. The iteration cap counts Newton
/// updates and must be between 1 and 10,000. Raises ValueError for unsupported
/// or undefined evaluations or nonconvergence.
#[pyfunction]
#[pyo3(signature = (expr, var, x0, tol = 1e-12, max_iter = 100))]
fn nsolve(
    expr: &Bound<'_, PyAny>,
    var: &Bound<'_, PyAny>,
    x0: f64,
    tol: f64,
    max_iter: i64,
) -> PyResult<f64> {
    if !x0.is_finite() {
        return Err(PyValueError::new_err("x0 must be finite"));
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(PyValueError::new_err("tol must be positive and finite"));
    }
    if !(1..=MAX_ITERATIONS).contains(&max_iter) {
        return Err(PyValueError::new_err(format!(
            "max_iter must be between 1 and {MAX_ITERATIONS}"
        )));
    }
    let py = expr.py();
    let expr = super::coerce_equation(expr)?;
    let var = PyExpr::coerce_symbol(var)?;
    py.detach(|| newton(&expr, &var, x0, tol, max_iter))
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

/// Why one bounded Newton attempt stopped without a usable root.
#[derive(Debug, thiserror::Error)]
enum NewtonError {
    #[error("{0}")]
    Evaluation(String),
    #[error("{0}")]
    Differentiation(String),
    #[error("Newton iteration encountered a zero derivative")]
    ZeroDerivative,
    #[error(
        "Newton iteration encountered a zero derivative at a residual that rounds to \
         zero at maximum precision"
    )]
    UnverifiableZero,
    #[error("Newton iteration produced a non-finite iterate")]
    NonFiniteIterate,
    #[error("Newton iteration stagnated before convergence")]
    Stagnation,
    #[error("Newton iteration did not converge after {0} updates")]
    IterationLimit(i64),
}

/// One evaluated residual together with the precision and bindings that produced it.
struct Evaluation {
    precision: BinaryPrecision,
    bindings: BTreeMap<Symbol, HighPrecisionReal>,
    value: HighPrecisionReal,
}

impl Evaluation {
    fn at(
        expr: &Expr,
        var: &Symbol,
        x: f64,
        precision: BinaryPrecision,
    ) -> Result<Self, NewtonError> {
        let bindings = BTreeMap::from([(var.clone(), binding(x, precision)?)]);
        let value = evaluate(expr, &bindings, precision)?;
        Ok(Self {
            precision,
            bindings,
            value,
        })
    }
}

/// What a residual that evaluated to zero at the current precision means.
enum ZeroResolution {
    /// The residual evaluates to zero and the derivative is nonzero at maximum precision.
    /// This is numerical evidence, not an exactness certificate.
    NumericallySimpleRoot,
    /// Exact rational substitution into a polynomial source proves a zero residual.
    ExactPolynomialRoot,
    /// Fixed-point underflow hid a nonzero residual; continue at the returned precision.
    Refined(Evaluation),
    /// The residual and its derivative are both zero at maximum precision.
    Unverifiable,
}

fn newton(
    expr: &Expr,
    var: &Symbol,
    mut x: f64,
    tol: f64,
    max_iter: i64,
) -> Result<f64, NewtonError> {
    let precision = BinaryPrecision::new(WORK_PRECISION_BITS).expect("valid work precision");
    // Evaluate the source first: the native evaluator enforces depth and node
    // limits that are not part of formal differentiation.
    let mut evaluation = Evaluation::at(expr, var, x, precision)?;
    let derivative = differentiate(expr, var)
        .map_err(|error| NewtonError::Differentiation(error.to_string()))?;
    for updates in 0..=max_iter {
        if evaluation.value.is_zero() {
            match resolve_zero(expr, &derivative, var, x, evaluation.precision)? {
                ZeroResolution::NumericallySimpleRoot | ZeroResolution::ExactPolynomialRoot => {
                    return Ok(x);
                }
                ZeroResolution::Refined(refined) => evaluation = refined,
                ZeroResolution::Unverifiable => return Err(NewtonError::UnverifiableZero),
            }
        }
        let slope = evaluate(&derivative, &evaluation.bindings, evaluation.precision)?;
        if slope.is_zero() {
            return Err(NewtonError::ZeroDerivative);
        }
        let correction = evaluation
            .value
            .checked_div(&slope)
            .map_err(|error| NewtonError::Evaluation(error.to_string()))?;
        if converged(&evaluation.value, &correction, x, tol, evaluation.precision)? {
            return Ok(x);
        }
        if updates == max_iter {
            break;
        }
        let step = correction
            .to_f64()
            .filter(|step| step.is_finite())
            .ok_or(NewtonError::NonFiniteIterate)?;
        let next = x - step;
        if !next.is_finite() {
            return Err(NewtonError::NonFiniteIterate);
        }
        if next == x {
            return Err(NewtonError::Stagnation);
        }
        x = next;
        evaluation = Evaluation::at(expr, var, x, evaluation.precision)?;
    }
    Err(NewtonError::IterationLimit(max_iter))
}

/// Resolves a zero residual without trusting a fixed-point underflow as a root.
fn resolve_zero(
    expr: &Expr,
    derivative: &Expr,
    var: &Symbol,
    x: f64,
    mut precision: BinaryPrecision,
) -> Result<ZeroResolution, NewtonError> {
    loop {
        if precision.bits() == MAX_BINARY_PRECISION_BITS {
            if exact_polynomial_zero(expr, var, x) {
                return Ok(ZeroResolution::ExactPolynomialRoot);
            }
            let bindings = BTreeMap::from([(var.clone(), binding(x, precision)?)]);
            let slope = evaluate(derivative, &bindings, precision)?;
            return Ok(if slope.is_zero() {
                ZeroResolution::Unverifiable
            } else {
                ZeroResolution::NumericallySimpleRoot
            });
        }
        precision = BinaryPrecision::new((precision.bits() * 2).min(MAX_BINARY_PRECISION_BITS))
            .expect("bounded precision");
        let refined = Evaluation::at(expr, var, x, precision)?;
        if !refined.value.is_zero() {
            return Ok(ZeroResolution::Refined(refined));
        }
    }
}

/// Proves a zero residual by exact rational substitution when the source is polynomial.
fn exact_polynomial_zero(expr: &Expr, var: &Symbol, x: f64) -> bool {
    let Ok(polynomial) = Polynomial::from_expr(expr) else {
        return false;
    };
    let variable_index = polynomial
        .variables()
        .iter()
        .position(|symbol| symbol == var);
    let point = BigRational::from_float(x).expect("start is finite");
    let mut total = BigRational::zero();
    for (exponents, coefficient) in polynomial.terms() {
        let exponent = variable_index
            .and_then(|index| exponents.get(index).copied())
            .unwrap_or(0);
        let Ok(exponent) = i32::try_from(exponent) else {
            return false;
        };
        total += coefficient * point.pow(exponent);
    }
    total.is_zero()
}

fn converged(
    value: &HighPrecisionReal,
    correction: &HighPrecisionReal,
    x: f64,
    tol: f64,
    precision: BinaryPrecision,
) -> Result<bool, NewtonError> {
    let tolerance = HighPrecisionReal::from_f64(tol, precision)
        .map_err(|error| NewtonError::Evaluation(error.to_string()))?;
    if value.abs().compare(&tolerance).map_err(compare_error)? == Ordering::Greater {
        return Ok(false);
    }
    let scale = HighPrecisionReal::from_f64(x.abs().max(1.0), precision)
        .map_err(|error| NewtonError::Evaluation(error.to_string()))?;
    let bound = tolerance
        .checked_mul(&scale)
        .map_err(|error| NewtonError::Evaluation(error.to_string()))?;
    Ok(correction.abs().compare(&bound).map_err(compare_error)? != Ordering::Greater)
}

fn binding(x: f64, precision: BinaryPrecision) -> Result<HighPrecisionReal, NewtonError> {
    HighPrecisionReal::from_f64(x, precision)
        .map_err(|error| NewtonError::Evaluation(error.to_string()))
}

fn evaluate(
    expr: &Expr,
    bindings: &BTreeMap<Symbol, HighPrecisionReal>,
    precision: BinaryPrecision,
) -> Result<HighPrecisionReal, NewtonError> {
    evaluate_real(expr, bindings, precision)
        .map_err(|error| NewtonError::Evaluation(error.to_string()))
}

fn compare_error(error: symrs::HighPrecisionError) -> NewtonError {
    NewtonError::Evaluation(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::{NewtonError, newton};
    use symrs::{Expr, Symbol};

    fn x() -> Expr {
        Expr::symbol("x")
    }

    fn variable() -> Symbol {
        Symbol::new("x")
    }

    #[test]
    fn strictly_positive_exponential_is_not_accepted_at_an_underflowing_start() {
        let expression = Expr::apply("exp", [x()]);
        assert!(matches!(
            newton(&expression, &variable(), -1000.0, 1e-12, 3),
            Err(NewtonError::IterationLimit(3))
        ));
    }

    #[test]
    fn strictly_positive_exponential_is_not_accepted_beyond_fixed_point_range() {
        let expression = Expr::apply("exp", [x()]);
        assert!(matches!(
            newton(&expression, &variable(), -1_000_000.0, 1e-12, 10),
            Err(NewtonError::UnverifiableZero)
        ));
    }

    #[test]
    fn small_scaled_linear_root_converges_in_one_update() {
        let scaled = Expr::mul([
            Expr::rational(1_i128, 10_i128.pow(20)).expect("nonzero denominator"),
            Expr::add([x(), Expr::integer(-2)]),
        ]);
        assert_eq!(newton(&scaled, &variable(), 1.0, 1e-12, 1).unwrap(), 2.0);
    }

    #[test]
    fn transcendental_root_preserves_quadratic_convergence() {
        let expression = Expr::add([
            Expr::apply("cos", [x()]),
            Expr::mul([Expr::integer(-1), x()]),
        ]);
        let root = newton(&expression, &variable(), 0.5, 1e-12, 100).unwrap();
        assert!((root - 0.739_085_133_215_160_7).abs() < 1e-12);
    }

    #[test]
    fn tangent_equation_converges_near_pi_over_four() {
        let expression = Expr::add([Expr::apply("tan", [x()]), Expr::integer(-1)]);
        let root = newton(&expression, &variable(), 0.5, 1e-12, 100).unwrap();
        assert!((root - std::f64::consts::FRAC_PI_4).abs() < 1e-12);
    }

    #[test]
    fn zero_derivative_without_a_root_is_typed() {
        let expression = Expr::add([Expr::pow(x(), 2).expect("square"), Expr::integer(-2)]);
        assert!(matches!(
            newton(&expression, &variable(), 0.0, 1e-12, 100),
            Err(NewtonError::ZeroDerivative)
        ));
    }

    #[test]
    fn exact_multiple_roots_are_preserved_by_dyadic_substitution() {
        let squared_shift = Expr::pow(Expr::add([x(), Expr::integer(-2)]), 2).expect("square");
        assert_eq!(
            newton(&squared_shift, &variable(), 2.0, 1e-12, 100).unwrap(),
            2.0
        );
        let square = Expr::pow(x(), 2).expect("square");
        assert_eq!(newton(&square, &variable(), 0.0, 1e-12, 100).unwrap(), 0.0);
    }
}
