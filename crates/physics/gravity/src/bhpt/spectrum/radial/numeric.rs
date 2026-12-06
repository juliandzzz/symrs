//! Continued-fraction evaluation and seeded Schwarzschild mode search.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Signed;
use symrs::{
    BinaryPrecision, HighPrecisionComplex, HighPrecisionError, HighPrecisionReal, evaluate_complex,
};
use symrs_core::{Symbol, sym};

use super::{LeaverRadial, SpectrumError, schwarzschild_radial_in_u};

const U_SYMBOL: &str = "u";

/// Returns the truncated (uninverted) Schwarzschild Leaver residual
/// `beta_0 - alpha_0*gamma_1/(beta_1 - alpha_1*gamma_2/(...))`, ending
/// at `beta_depth` (depth zero gives `beta_0`). The input is `w = M*omega`.
///
/// Evaluates the exact recurrence at the input's working precision.
/// A small residual at one depth alone does not bound the omitted tail.
///
/// # Errors
/// Returns an error for an inadmissible mode, a singular denominator
/// at working precision, or a numerical evaluation/arithmetic failure.
pub fn schwarzschild_leaver_residual(
    spin: i32,
    ell: u32,
    w: &HighPrecisionComplex,
    depth: u32,
) -> Result<HighPrecisionComplex, SpectrumError> {
    let radial = schwarzschild_radial_in_u(spin, ell, &sym(U_SYMBOL))?;
    evaluate_residual(&radial, w, depth)
}

/// Finds a zero of the uninverted Schwarzschild Leaver fraction near two seeds
/// for `w = M*omega`. The seeds select the branch; no overtone is inferred.
///
/// Uses at most 24 complex secant steps. The residual components must be less
/// than `2^-60` at `depth` and `2^-55` at twice that depth. This numerical
/// check is not a bound on the omitted tail or a proof of uniqueness.
///
/// # Errors
/// Rejects invalid modes, zero or overflowing depths, and seeds with unequal
/// precision or less than 80 fractional bits. Returns an error on a pole or
/// if the iteration and deeper check do not both converge.
pub fn schwarzschild_leaver_root(
    spin: i32,
    ell: u32,
    mut previous: HighPrecisionComplex,
    mut current: HighPrecisionComplex,
    depth: u32,
) -> Result<HighPrecisionComplex, SpectrumError> {
    let deeper_depth = depth
        .checked_mul(2)
        .filter(|&value| value != 0)
        .ok_or(SpectrumError::InvalidRootDepth(depth))?;
    if current.precision().bits() < 80 {
        return Err(SpectrumError::InsufficientRootPrecision);
    }
    if current.checked_sub(&previous)?.is_zero() {
        return Err(SpectrumError::RootNotConverged);
    }
    let radial = schwarzschild_radial_in_u(spin, ell, &sym(U_SYMBOL))?;
    let mut old_residual = evaluate_residual(&radial, &previous, depth)?;
    for _ in 0..24 {
        let residual = evaluate_residual(&radial, &current, depth)?;
        if small_residual(&residual, 60) {
            let deeper = evaluate_residual(&radial, &current, deeper_depth)?;
            if small_residual(&deeper, 55) {
                return Ok(current);
            }
            return Err(SpectrumError::RootNotConverged);
        }
        let slope_numerator = residual.checked_sub(&old_residual)?;
        if slope_numerator.is_zero() {
            break;
        }
        let step = residual
            .checked_div(&slope_numerator)?
            .checked_mul(&current.checked_sub(&previous)?)?;
        previous = current;
        current = previous.checked_sub(&step)?;
        old_residual = residual;
    }
    Err(SpectrumError::RootNotConverged)
}

/// The positive-real Schwarzschild gravitational fundamental (`s = -2`,
/// `ell = 2`, `n = 0`), in units `w = M*omega`.
///
///
/// # Errors
/// Returns the numerical error from the continued fraction or root iteration.
/// See [Berti, Cardoso & Starinets (2009), §4.6 and §5.1](https://arxiv.org/abs/0905.2975).
pub fn schwarzschild_gravitational_fundamental() -> Result<HighPrecisionComplex, SpectrumError> {
    let precision = BinaryPrecision::new(160)?;
    let seed = |real, imaginary| {
        HighPrecisionComplex::new(
            HighPrecisionReal::from_f64(real, precision)?,
            HighPrecisionReal::from_f64(imaginary, precision)?,
        )
    };
    schwarzschild_leaver_root(-2, 2, seed(0.36, -0.10)?, seed(0.40, -0.10)?, 512)
}

fn evaluate_residual(
    radial: &LeaverRadial,
    w: &HighPrecisionComplex,
    depth: u32,
) -> Result<HighPrecisionComplex, SpectrumError> {
    let precision = w.precision();
    // The shared template uses u = i*w, a rotation in the complex plane.
    let u = HighPrecisionComplex::new(
        HighPrecisionReal::zero(precision).checked_sub(w.imaginary())?,
        w.real().clone(),
    )?;
    let bindings = BTreeMap::from([(Symbol::new(U_SYMBOL), u)]);
    let [alpha, beta, gamma] = radial.rows.each_ref().map(|[a, b, c]| {
        Ok::<_, SpectrumError>([
            evaluate_complex(a, &bindings, precision)?,
            evaluate_complex(b, &bindings, precision)?,
            evaluate_complex(c, &bindings, precision)?,
        ])
    });
    let (alpha, beta, gamma) = (alpha?, beta?, gamma?);
    let index = |n: u32| {
        HighPrecisionReal::from_integer(&n.into(), precision).map(HighPrecisionComplex::from_real)
    };
    let depth_index = index(depth)?;
    let mut denominator = quadratic_at(&beta, &depth_index)?;
    let mut next_gamma = quadratic_at(&gamma, &depth_index)?;
    for n in (0..depth).rev() {
        if denominator.is_zero() {
            return Err(SpectrumError::ContinuedFractionPole(n + 1));
        }
        let n = index(n)?;
        let tail = quadratic_at(&alpha, &n)?
            .checked_mul(&next_gamma)?
            .checked_div(&denominator)?;
        denominator = quadratic_at(&beta, &n)?.checked_sub(&tail)?;
        next_gamma = quadratic_at(&gamma, &n)?;
    }
    Ok(denominator)
}

fn quadratic_at(
    [a, b, c]: &[HighPrecisionComplex; 3],
    n: &HighPrecisionComplex,
) -> Result<HighPrecisionComplex, HighPrecisionError> {
    a.checked_add(&n.checked_mul(&b.checked_add(&n.checked_mul(c)?)?)?)
}

fn small_residual(residual: &HighPrecisionComplex, bits: usize) -> bool {
    let tolerance = BigRational::new(1.into(), BigInt::from(1) << bits);
    residual.real().to_rational().abs() < tolerance
        && residual.imaginary().to_rational().abs() < tolerance
}
