//! Static massless-scalar and tensor-type gravitational response on Schwarzschild–Tangherlini.

use num_rational::BigRational;
use num_traits::One;
use symrs::math::{SpecialFunctionRequest, normalize_special_function};
use symrs::{cos, pi, sin};
use symrs_core::Expr;

use super::{ResponseError, exact, q};

/// The source-normalized static response in `X = (r₊/r)^(D-3)`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TangherliniResponse {
    /// The horizon solution terminates and the independent response vanishes.
    Vanishing,
    /// Coefficient of `X^(1+h)` for a source with leading term `X^(-h)`.
    Finite(Expr),
    /// Coefficient of `X^(1+h) log X` for a unit source.
    /// The finite response at this order depends on the subtraction scale.
    Logarithmic(BigRational),
}

/// Computes the dimensionless static scalar response for `D >= 4`.
///
/// With `h = ell/(D-3)`, the horizon-normalized field is
/// `X^(-h) ₂F₁(-h,-h;1;1-X)`. Its two asymptotic exponents are `-h` and
/// `1+h`. The connection and distinct resonances follow Hui et al.,
/// [arXiv:2010.00593](https://arxiv.org/abs/2010.00593), §4.1.
///
/// # Errors
/// Returns an error for `D < 4` or if the symbolic coefficient cannot be constructed.
pub fn tangherlini_scalar_response(
    dimension: u32,
    ell: u32,
) -> Result<TangherliniResponse, ResponseError> {
    if dimension < 4 {
        return Err(ResponseError::SpacetimeDimension(dimension));
    }
    solve(dimension, ell)
}

/// Computes the static Kodama–Ishibashi tensor-type gravitational response.
///
/// In `δgᵢⱼ = 2 r² H_T Tᵢⱼ`, the coefficient is for the metric amplitude
/// `H_T` (not for `δgᵢⱼ` or the rescaled master field). The tensor eigenvalue
/// plus the spherical curvature term is `k_T² + 2 = ell(ell+D-3)`.
/// Thus the static equation for `H_T` is the massless scalar equation:
/// `(r^(D-2) f H_T')' - ell(ell+D-3) r^(D-4) H_T = 0`,
/// where `f = 1 - X`. See Kodama and Ishibashi,
/// [arXiv:hep-th/0305147](https://arxiv.org/abs/hep-th/0305147), Eqs. (5.1)–(5.4).
/// This does not describe the scalar-type or vector-type gravitational sectors.
///
/// # Errors
/// Returns an error unless `D >= 5`, `ell >= 2`, and the coefficient can be constructed.
pub fn tangherlini_tensor_response(
    dimension: u32,
    ell: u32,
) -> Result<TangherliniResponse, ResponseError> {
    if dimension < 5 {
        return Err(ResponseError::TensorSpacetimeDimension(dimension));
    }
    if ell < 2 {
        return Err(ResponseError::SpinMultipole { ell, spin: 2 });
    }
    solve(dimension, ell)
}

fn solve(dimension: u32, ell: u32) -> Result<TangherliniResponse, ResponseError> {
    let h = BigRational::new(ell.into(), (dimension - 3).into());
    if h.is_integer() {
        return Ok(TangherliniResponse::Vanishing);
    }
    let gap = &h * q(2) + BigRational::one();
    if gap.is_integer() {
        let gap_integer = 2 * u64::from(ell) / u64::from(dimension - 3) + 1;
        return Ok(TangherliniResponse::Logarithmic(log_coefficient(
            &h,
            gap_integer,
        )));
    }
    let gamma =
        |argument| normalize_special_function(SpecialFunctionRequest::Gamma(exact(argument)));
    // Reduce tan(πh) to its central period. Since half-integer h is
    // excluded, cos(phase) > 0. The remaining factors in the closed
    // denominator are positive too (π > 0 and Γ(x) > 0 for x > 0).
    let phase = Expr::mul([pi(), exact(&h - h.round())]);
    let denominator = Expr::mul([
        exact(q(2)),
        pi(),
        cos(&phase),
        gamma(gap.clone())?,
        gamma(gap + BigRational::one())?,
    ]);
    let inverse = Expr::pow(denominator, -1)?.without_conditions();
    let coefficient = Expr::mul([
        sin(phase),
        Expr::pow(gamma(h + BigRational::one())?, 4)?,
        inverse,
    ]);
    Ok(TangherliniResponse::Finite(coefficient))
}

fn log_coefficient(h: &BigRational, gap: u64) -> BigRational {
    // Advance the source recurrence until its first zero denominator.
    // The operator on X^(1+h) log(X) contributes +gap at that order.
    let mut previous = BigRational::one();
    for j in 1..gap {
        let exponent = q(j - 1) - h;
        let denominator = q(j) * (q(j) - q(gap));
        previous *= &exponent * &exponent / denominator;
    }
    previous * h * h / q(gap)
}
