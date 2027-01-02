//! Bounded real Newton iteration using native differentiation and evaluation.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::Zero;

use crate::math::{
    BinaryPrecision, DifferentiationError, HighPrecisionError, HighPrecisionReal,
    NumericEvaluationError, evaluate_real,
};
use crate::{Expr, Polynomial, Symbol, differentiate};

// Exactly represents every finite f64 start and iterate, including subnormals.
const WORK_PRECISION_BITS: u32 = f64::MANTISSA_DIGITS + f64::MIN_EXP.unsigned_abs();

/// Why one bounded Newton attempt stopped without a usable root.
#[derive(Debug, thiserror::Error)]
pub enum NewtonError {
    #[error("x0 must be finite")]
    InvalidStart,
    #[error("tol must be positive and finite")]
    InvalidTolerance,
    #[error("max_iter must be between 1 and {}", i64::MAX)]
    InvalidBudget,
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error(transparent)]
    Evaluation(#[from] NumericEvaluationError),
    #[error(transparent)]
    Arithmetic(#[from] HighPrecisionError),
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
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

/// A real Newton iteration with a finite initial point and a positive update budget.
#[derive(Debug, Clone, Copy)]
pub struct NewtonIteration {
    start: f64,
    tol: f64,
    max_iter: i64,
}

impl NewtonIteration {
    /// Validate the initial point, absolute tolerance and maximum number of updates.
    pub fn new(start: f64, tol: f64, max_iter: i64) -> Result<Self, NewtonError> {
        if !start.is_finite() {
            return Err(NewtonError::InvalidStart);
        }
        if !tol.is_finite() || tol <= 0.0 {
            return Err(NewtonError::InvalidTolerance);
        }
        if max_iter <= 0 {
            return Err(NewtonError::InvalidBudget);
        }
        Ok(Self {
            start,
            tol,
            max_iter,
        })
    }

    /// Solve `expr = 0` with a binary64 iterate and high-precision residuals.
    /// Both the absolute residual and the correction scaled by `max(1, |x|)`
    /// must meet the tolerance. Rounded zeros are rechecked at higher precision.
    pub fn solve(self, expr: &Expr, var: &Symbol) -> Result<f64, NewtonError> {
        let Self {
            start: mut x,
            tol,
            max_iter,
        } = self;
        let precision = BinaryPrecision::new(WORK_PRECISION_BITS)?;
        symrs_core::check_cancelled()?;
        // Evaluate the source first: the native evaluator enforces depth and node
        // limits that are not part of formal differentiation.
        let mut evaluation = Evaluation::at(expr, var, x, precision)?;
        let derivative = differentiate(expr, var)?;
        for updates in 0..=max_iter {
            symrs_core::check_cancelled()?;
            if evaluation.value.is_zero() {
                match resolve_zero(expr, &derivative, var, x, evaluation.precision)? {
                    ZeroResolution::NumericallySimpleRoot | ZeroResolution::ExactPolynomialRoot => {
                        return Ok(x);
                    }
                    ZeroResolution::Refined(refined) => evaluation = refined,
                    ZeroResolution::Unverifiable => return Err(NewtonError::UnverifiableZero),
                }
            }
            let slope = evaluate_real(&derivative, &evaluation.bindings, evaluation.precision)?;
            if slope.is_zero() {
                return Err(NewtonError::ZeroDerivative);
            }
            let correction = evaluation.value.checked_div(&slope)?;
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
        let bindings = BTreeMap::from([(var.clone(), HighPrecisionReal::from_f64(x, precision)?)]);
        let value = evaluate_real(expr, &bindings, precision)?;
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

/// Resolves a zero residual without trusting a fixed-point underflow as a root.
fn resolve_zero(
    expr: &Expr,
    derivative: &Expr,
    var: &Symbol,
    x: f64,
    mut precision: BinaryPrecision,
) -> Result<ZeroResolution, NewtonError> {
    loop {
        symrs_core::check_cancelled()?;
        let Some(next) = precision.next_adaptive() else {
            if exact_polynomial_zero(expr, var, x)? {
                return Ok(ZeroResolution::ExactPolynomialRoot);
            }
            let bindings =
                BTreeMap::from([(var.clone(), HighPrecisionReal::from_f64(x, precision)?)]);
            let slope = evaluate_real(derivative, &bindings, precision)?;
            return Ok(if slope.is_zero() {
                ZeroResolution::Unverifiable
            } else {
                ZeroResolution::NumericallySimpleRoot
            });
        };
        precision = next;
        let refined = Evaluation::at(expr, var, x, precision)?;
        if !refined.value.is_zero() {
            return Ok(ZeroResolution::Refined(refined));
        }
    }
}

/// Proves a zero residual by exact rational substitution when the source is polynomial.
fn exact_polynomial_zero(expr: &Expr, var: &Symbol, x: f64) -> Result<bool, NewtonError> {
    let Ok(polynomial) = Polynomial::from_expr(expr) else {
        return Ok(false);
    };
    let variable_index = polynomial
        .variables()
        .iter()
        .position(|symbol| symbol == var);
    let point = BigRational::from_float(x).expect("start is finite");
    let mut total = BigRational::zero();
    for (exponents, coefficient) in polynomial.terms() {
        symrs_core::check_cancelled()?;
        let exponent = variable_index
            .and_then(|index| exponents.get(index).copied())
            .unwrap_or(0);
        let Ok(exponent) = i32::try_from(exponent) else {
            return Ok(false);
        };
        total += coefficient * point.pow(exponent);
    }
    Ok(total.is_zero())
}

fn converged(
    value: &HighPrecisionReal,
    correction: &HighPrecisionReal,
    x: f64,
    tol: f64,
    precision: BinaryPrecision,
) -> Result<bool, NewtonError> {
    let tolerance = HighPrecisionReal::from_f64(tol, precision)?;
    if value.abs().compare(&tolerance)? == Ordering::Greater {
        return Ok(false);
    }
    let scale = HighPrecisionReal::from_f64(x.abs().max(1.0), precision)?;
    let bound = tolerance.checked_mul(&scale)?;
    Ok(correction.abs().compare(&bound)? != Ordering::Greater)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn newton(
        expr: &Expr,
        var: &Symbol,
        x: f64,
        tol: f64,
        max_iter: i64,
    ) -> Result<f64, NewtonError> {
        NewtonIteration::new(x, tol, max_iter)?.solve(expr, var)
    }

    #[test]
    fn newton_accepts_large_budgets_and_stops_on_cancellation() {
        assert_eq!(
            newton(&x(), &variable(), 1.0, 1e-12, i64::MAX).unwrap(),
            0.0
        );
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        let result = symrs_core::with_cancellation(&token, || {
            newton(&x(), &variable(), 1.0, 1e-12, i64::MAX)
        });
        assert!(matches!(result, Err(NewtonError::Cancelled(_))));
    }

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
