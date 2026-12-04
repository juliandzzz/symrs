//! Exact KdV Darboux transformations and sine-Gordon Bianchi superposition.
//!
//! KdV uses `u_t + 6u u_x + u_xxx = 0` and the spectral operator `D_x² + u`.
//! Sine-Gordon uses light-cone coordinates with `θ_xt = sin(θ)`. Its formulas
//! use the real local chart `q = tan(θ/4)`, where the field is `4 atan(q)`
//! up to a locally constant multiple of `4π`. Chart poles are not points of
//! this representation. A `2π` shift is a different chart value and need not
//! preserve the same signed Bäcklund relations.
//!
//! A zero returned by a residual routine certifies the identity on the
//! stated domain. Normalization is not complete for arbitrary expressions.

use symrs::math::DifferentiationError;
use symrs_core::{Expr, ExprError, Symbol};
use thiserror::Error;

use crate::symbolic::{diff, is_zero, normalize};

/// An exact KdV field and a tau function generating it by `u = 2 (log τ)_xx`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KdvSoliton {
    tau: Expr,
    field: Expr,
}

/// Invalid soliton parameters or failure of a required symbolic operation.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum SolitonError {
    #[error("space and time must be distinct symbols")]
    CoincidentCoordinates,
    #[error("wave parameters and phase offsets must be independent of space and time")]
    CoordinateDependentParameter,
    #[error("the wave parameter must be nonzero")]
    ZeroParameter,
    #[error("the wave parameters must be distinct up to sign")]
    DegeneratePair,
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    #[error(transparent)]
    Expression(#[from] ExprError),
}

impl KdvSoliton {
    pub fn tau(&self) -> &Expr {
        &self.tau
    }

    pub fn field(&self) -> &Expr {
        &self.field
    }
}

/// Applies one Darboux step `u ↦ u + 2 ∂ₓ(φₓ/φ)` on `φ ≠ 0`.
/// The seed must satisfy both Lax equations for `u` (see [`kdv_seed_residuals`]);
/// this constructor does not solve or check them.
pub fn kdv_darboux(u: &Expr, phi: &Expr, x: &Symbol) -> Result<Expr, SolitonError> {
    Ok(u + twice_log_xx(phi, x)?)
}

/// Returns the normalized spectral and temporal seed residuals, in that order:
/// `φ_xx + (u - λ)φ` and `φ_t + 4φ_xxx + 6uφ_x + 3u_xφ`.
/// The spectral parameter `λ` must be independent of `x` and `t`.
pub fn kdv_seed_residuals(
    u: &Expr,
    phi: &Expr,
    lambda: &Expr,
    x: &Symbol,
    t: &Symbol,
) -> Result<[Expr; 2], SolitonError> {
    require_constants([lambda], x, t)?;
    let phi_x = diff(phi, x)?;
    let phi_xx = diff(&phi_x, x)?;
    let spectral = &phi_xx + (u - lambda) * phi;
    let temporal = diff(phi, t)? + 4 * diff(&phi_xx, x)? + 6 * u * phi_x + 3 * diff(u, x)? * phi;
    Ok([normalize(&spectral), normalize(&temporal)])
}

/// Applies two Darboux steps using seeds for the same `u` at distinct eigenvalues.
///
/// With `W = φ₁φ₂ₓ − φ₁ₓφ₂`, the second seed after the first step is
/// `(Dₓ − φ₁ₓ/φ₁)φ₂ = W/φ₁`. The two logarithmic derivatives add to `Wₓ/W`,
/// so the result is regular wherever `W ≠ 0`, even across zeros of a seed
/// used in the intermediate step. Swapping the seeds only negates `W`.
pub fn kdv_crum_two(u: &Expr, seeds: [&Expr; 2], x: &Symbol) -> Result<Expr, SolitonError> {
    let [first, second] = seeds;
    let wronskian = first * diff(second, x)? - diff(first, x)? * second;
    kdv_darboux(u, &wronskian, x)
}

/// Dresses the vacuum with a nonzero real `k` and constant phase offset.
/// With `η = k x − 4 k³ t + offset`, the seed is `exp(-η)(1 + exp(2η))`
/// and the returned tau drops the exponential gauge, which does not affect `u`.
pub fn kdv_one_soliton(
    k: &Expr,
    offset: &Expr,
    x: &Symbol,
    t: &Symbol,
) -> Result<KdvSoliton, SolitonError> {
    require_constants([k, offset], x, t)?;
    let k = guard_nonzero(k, SolitonError::ZeroParameter)?;
    kdv_soliton(1 + kdv_exponential(&k, offset, x, t)?, x)
}

/// Dresses the vacuum twice using real `(k, offset)` pairs with `k₁k₂ ≠ 0`
/// and `k₁ ≠ ±k₂`.
///
/// Write `Eᵢ = exp(2(kᵢ x − 4kᵢ³ t + offsetᵢ))` and `r = (k₂−k₁)/(k₂+k₁)`.
/// The vacuum eigenfunctions `exp(-η₁)(1+r E₁)` and `exp(-η₂)(1-r E₂)` have
/// Wronskian `(k₁−k₂) exp(-η₁-η₂) τ`, where `τ = 1 + E₁ + E₂ + r² E₁ E₂`.
/// Dropping this nonzero gauge gives the positive real tau, irrespective of
/// seed order, hence the same field as either route in [`kdv_crum_two`].
pub fn kdv_two_soliton(
    waves: [(&Expr, &Expr); 2],
    x: &Symbol,
    t: &Symbol,
) -> Result<KdvSoliton, SolitonError> {
    let [(k1, offset1), (k2, offset2)] = waves;
    require_constants([k1, k2, offset1, offset2], x, t)?;
    let (k1, k2, sum, difference) = distinct_pair(k1, k2)?;
    let interaction = difference.div(&sum)?.pow_i64(2)?;
    let e1 = kdv_exponential(&k1, offset1, x, t)?;
    let e2 = kdv_exponential(&k2, offset2, x, t)?;
    kdv_soliton(1 + &e1 + &e2 + interaction * e1 * e2, x)
}

/// Evaluates half the Hirota residual `(DₓDₜ + Dₓ⁴)(τ · τ)` exactly.
/// A normalized zero certifies the KdV equation for `2 (log |τ|)_xx` on the
/// nonzero locus of `τ`; the verifier does not establish that the locus is nonempty.
pub fn kdv_tau_residual(tau: &Expr, x: &Symbol, t: &Symbol) -> Result<Expr, SolitonError> {
    require_constants([], x, t)?;
    let tau_x = diff(tau, x)?;
    let tau_xx = diff(&tau_x, x)?;
    let tau_xxx = diff(&tau_xx, x)?;
    let tau_xxxx = diff(&tau_xxx, x)?;
    let tau_t = diff(tau, t)?;
    let tau_xt = diff(&tau_x, t)?;
    let residual =
        tau * (tau_xt + tau_xxxx) - tau_x * (tau_t + 4 * tau_xxx) + 3 * &tau_xx * &tau_xx;
    Ok(normalize(&residual))
}

/// Materializes the principal local lift of `q = tan(θ/4)` as `4 atan(q)`.
#[must_use]
pub fn sine_gordon_angle(q: &Expr) -> Expr {
    4 * Expr::arctan(q.clone())
}

/// Returns the quarter-angle tangent obtained by a Bäcklund step from the vacuum:
/// `exp(a x + t/a + offset)` for a nonzero real `a` and a constant offset.
pub fn sine_gordon_one_soliton_tangent(
    a: &Expr,
    offset: &Expr,
    x: &Symbol,
    t: &Symbol,
) -> Result<Expr, SolitonError> {
    require_constants([a, offset], x, t)?;
    let a = guard_nonzero(a, SolitonError::ZeroParameter)?;
    sine_gordon_exponential(&a, offset, x, t)
}

/// Superposes two Bäcklund images from a common seed in the quarter-angle chart.
/// The parameters `a, b` are distinct nonzero real constants; `q₁` is the
/// image with `a` and `q₂` with `b`. If the input edges satisfy the convention
/// of [`sine_gordon_backlund_residuals`], the result closes both opposite edges
/// (from `q₁` with `b`, and from `q₂` with `a`).
///
/// With `θ₀, θ₁, θ₂` the input angles, Bianchi permutability gives
/// `tan((θ₁₂−θ₀)/4) = (a+b)/(b−a) tan((θ₁−θ₂)/4)` where both sides are finite.
/// The homogeneous tangent addition formula used here also covers points where
/// an intermediate tangent has a pole but the output chart is finite.
pub fn sine_gordon_bianchi(
    seed: &Expr,
    first: &Expr,
    second: &Expr,
    a: &Expr,
    b: &Expr,
) -> Result<Expr, SolitonError> {
    let a = guard_nonzero(a, SolitonError::ZeroParameter)?;
    let b = guard_nonzero(b, SolitonError::ZeroParameter)?;
    let difference = guard_nonzero(&(&b - &a), SolitonError::DegeneratePair)?;
    bianchi_tangent(seed, first, second, &(a + b), &difference)
}

/// Applies [`sine_gordon_bianchi`] to two vacuum images specified by `(a, offset)`.
/// The two real, nonzero parameters must be distinct up to sign. On this
/// vacuum branch the chart denominator is `(b−a)(1 + exp(η₁) exp(η₂))`, which
/// does not vanish for the allowed real parameters.
pub fn sine_gordon_two_soliton_tangent(
    waves: [(&Expr, &Expr); 2],
    x: &Symbol,
    t: &Symbol,
) -> Result<Expr, SolitonError> {
    let [(a, offset1), (b, offset2)] = waves;
    require_constants([a, b, offset1, offset2], x, t)?;
    let (a, b, sum, difference) = distinct_pair(a, b)?;
    let first = sine_gordon_exponential(&a, offset1, x, t)?;
    let second = sine_gordon_exponential(&b, offset2, x, t)?;
    bianchi_tangent(&Expr::integer(0), &first, &second, &sum, &difference)
}

/// Evaluates the normalized sine-Gordon residual with its chart denominator cleared.
/// For `θ = 4 atan(q)`, the result is `(1+q²)² (θ_xt − sin θ) / 4`.
pub fn sine_gordon_residual(q: &Expr, x: &Symbol, t: &Symbol) -> Result<Expr, SolitonError> {
    require_constants([], x, t)?;
    let q_x = diff(q, x)?;
    let q_t = diff(q, t)?;
    let q_xt = diff(&q_x, t)?;
    let square = q.pow_i64(2)?;
    let residual = (1 + &square) * q_xt - 2 * q * q_x * q_t - q * (1 - square);
    Ok(normalize(&residual))
}

/// Evaluates the normalized residuals of the sine-Gordon Bäcklund equations
/// `(θ′+θ)_x = 2a sin((θ′−θ)/2)` and `(θ′−θ)_t = (2/a) sin((θ′+θ)/2)`.
///
/// The arguments are quarter-angle tangents, not angles. The two residuals
/// are scaled by `(1+q²)(1+q′²)/4` and `a(1+q²)(1+q′²)/4`, respectively.
/// These factors are nonzero for finite real chart values and nonzero real `a`.
pub fn sine_gordon_backlund_residuals(
    seed: &Expr,
    image: &Expr,
    a: &Expr,
    x: &Symbol,
    t: &Symbol,
) -> Result<[Expr; 2], SolitonError> {
    require_constants([a], x, t)?;
    let a = guard_nonzero(a, SolitonError::ZeroParameter)?;
    let seed_square = seed.pow_i64(2)?;
    let image_square = image.pow_i64(2)?;
    let seed_scale = 1 + &seed_square;
    let image_scale = 1 + &image_square;
    let left = image * (1 - seed_square);
    let right = seed * (1 - image_square);
    let spatial =
        diff(image, x)? * &seed_scale + diff(seed, x)? * &image_scale - &a * (&left - &right);
    let temporal =
        a * (diff(image, t)? * seed_scale - diff(seed, t)? * image_scale) - (left + right);
    Ok([normalize(&spatial), normalize(&temporal)])
}

fn kdv_soliton(tau: Expr, x: &Symbol) -> Result<KdvSoliton, SolitonError> {
    let field = twice_log_xx(&tau, x)?;
    Ok(KdvSoliton { tau, field })
}

fn twice_log_xx(seed: &Expr, x: &Symbol) -> Result<Expr, SolitonError> {
    let log_x = diff(seed, x)?.div(seed)?;
    Ok(2 * diff(&log_x, x)?)
}

fn kdv_exponential(k: &Expr, offset: &Expr, x: &Symbol, t: &Symbol) -> Result<Expr, SolitonError> {
    let phase =
        2 * k * Expr::symbol(x.name()) - 8 * k.pow_i64(3)? * Expr::symbol(t.name()) + 2 * offset;
    Ok(Expr::apply("exp", [phase]))
}

fn sine_gordon_exponential(
    a: &Expr,
    offset: &Expr,
    x: &Symbol,
    t: &Symbol,
) -> Result<Expr, SolitonError> {
    let phase = a * Expr::symbol(x.name()) + Expr::symbol(t.name()).div(a)? + offset;
    Ok(Expr::apply("exp", [phase]))
}

fn bianchi_tangent(
    seed: &Expr,
    first: &Expr,
    second: &Expr,
    parameter_sum: &Expr,
    parameter_difference: &Expr,
) -> Result<Expr, SolitonError> {
    let n = parameter_sum * (first - second);
    let d = parameter_difference * (1 + first * second);
    Ok((seed * &d + &n).div(&(d - seed * n))?)
}

fn distinct_pair(first: &Expr, second: &Expr) -> Result<(Expr, Expr, Expr, Expr), SolitonError> {
    let first = guard_nonzero(first, SolitonError::ZeroParameter)?;
    let second = guard_nonzero(second, SolitonError::ZeroParameter)?;
    let sum = guard_nonzero(&(&second + &first), SolitonError::DegeneratePair)?;
    let difference = guard_nonzero(&(&second - &first), SolitonError::DegeneratePair)?;
    Ok((first, second, sum, difference))
}

fn guard_nonzero(value: &Expr, error: SolitonError) -> Result<Expr, SolitonError> {
    if is_zero(value) {
        return Err(error);
    }
    Ok(value.with_conditions(value.pow_i64(-1)?.domain_conditions().iter().cloned()))
}

fn require_constants<'a>(
    parameters: impl IntoIterator<Item = &'a Expr>,
    x: &Symbol,
    t: &Symbol,
) -> Result<(), SolitonError> {
    if x == t {
        return Err(SolitonError::CoincidentCoordinates);
    }
    for parameter in parameters {
        if parameter
            .free_symbols_iter()
            .any(|symbol| symbol == x || symbol == t)
        {
            return Err(SolitonError::CoordinateDependentParameter);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
