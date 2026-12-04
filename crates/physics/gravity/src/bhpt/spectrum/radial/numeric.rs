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

/// Numerically solves for the Schwarzschild gravitational
/// fundamental with positive real part (`s = -2`, `l = 2`, `n = 0`), as `w = M*omega`.
///
/// A complex secant iteration at 160 fractional bits uses depth 512; the
/// returned point must also have both residual components smaller than
/// `2^-55` at depth 1024. This is a numerical verification, not a proof of
/// tail convergence, uniqueness, or the absence of other roots.
///
/// See [Berti, Cardoso & Starinets (2009), §4.6 and §5.1](https://arxiv.org/abs/0905.2975).
///
/// # Errors
/// Returns an error if the iteration or deeper residual test fails,
/// or if arithmetic encounters a pole or another numerical error.
pub fn schwarzschild_gravitational_fundamental() -> Result<HighPrecisionComplex, SpectrumError> {
    const DEPTH: u32 = 512;
    let precision = BinaryPrecision::new(160)?;
    let radial = schwarzschild_radial_in_u(-2, 2, &sym(U_SYMBOL))?;
    let seed = |hundredths| {
        HighPrecisionComplex::new(
            HighPrecisionReal::from_rational(&BigRational::new(hundredths, 100.into()), precision)?,
            HighPrecisionReal::from_rational(&BigRational::new((-1).into(), 10.into()), precision)?,
        )
    };
    let mut previous = seed(36.into())?;
    let mut current = seed(40.into())?;
    let mut old_residual = evaluate_residual(&radial, &previous, DEPTH)?;
    for _ in 0..24 {
        let residual = evaluate_residual(&radial, &current, DEPTH)?;
        if small_residual(&residual, 60) {
            let deeper = evaluate_residual(&radial, &current, 2 * DEPTH)?;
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
