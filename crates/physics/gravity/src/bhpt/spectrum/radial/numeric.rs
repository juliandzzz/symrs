//! Continued-fraction evaluation and seeded Schwarzschild mode search.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Signed;
use symrs::math::{
    BinaryPrecision, HighPrecisionComplex, HighPrecisionError, HighPrecisionReal,
    NumericEvaluationError, evaluate_complex,
};
use symrs_core::{Symbol, check_cancelled, sym};

use super::{LeaverRadial, SpectrumError, schwarzschild_radial_in_u};

const U_SYMBOL: &str = "u";

/// Optional work budget for a seeded Schwarzschild mode search.
#[derive(Clone, Copy, Debug)]
pub struct LeaverRootLimits {
    max_steps: usize,
}

impl Default for LeaverRootLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

impl LeaverRootLimits {
    /// Allow refinement until convergence, cancellation, or numerical failure.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_steps: usize::MAX,
        }
    }

    /// Allow at most `max_steps` secant updates. Zero checks the current seed only.
    #[must_use]
    pub const fn with_max_steps(mut self, max_steps: usize) -> Self {
        self.max_steps = max_steps;
        self
    }
}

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
/// Secant refinement has no default step budget. The residual components
/// must be less than `2^-60` at `depth` and `2^-55` at twice that depth.
/// This is not a bound on the omitted tail or a proof of uniqueness.
///
/// # Errors
/// Rejects invalid modes, zero or overflowing depths, and seeds with unequal
/// precision or less than 80 fractional bits. Returns an error on a pole or
/// if the iteration and deeper check do not both converge.
pub fn schwarzschild_leaver_root(
    spin: i32,
    ell: u32,
    previous: HighPrecisionComplex,
    current: HighPrecisionComplex,
    depth: u32,
) -> Result<HighPrecisionComplex, SpectrumError> {
    schwarzschild_leaver_root_with_limits(
        spin,
        ell,
        previous,
        current,
        depth,
        LeaverRootLimits::unbounded(),
    )
}

/// Searches as in [`schwarzschild_leaver_root`] with a caller-selected step budget.
///
/// # Errors
/// In addition to the errors from [`schwarzschild_leaver_root`], returns
/// [`SpectrumError::RootNotConverged`] if the update budget is exhausted.
pub fn schwarzschild_leaver_root_with_limits(
    spin: i32,
    ell: u32,
    mut previous: HighPrecisionComplex,
    mut current: HighPrecisionComplex,
    depth: u32,
    limits: LeaverRootLimits,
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
    let mut old_residual = None;
    let mut checkpoint = (previous.clone(), current.clone());
    for steps in 0..=limits.max_steps {
        check_cancelled().map_err(NumericEvaluationError::from)?;
        let residual = evaluate_residual(&radial, &current, depth)?;
        if small_residual(&residual, 60) {
            let deeper = evaluate_residual(&radial, &current, deeper_depth)?;
            if small_residual(&deeper, 55) {
                return Ok(current);
            }
            return Err(SpectrumError::RootNotConverged);
        }
        if steps == limits.max_steps {
            break;
        }
        let prior = match old_residual {
            Some(value) => value,
            None => evaluate_residual(&radial, &previous, depth)?,
        };
        let slope_numerator = residual.checked_sub(&prior)?;
        if slope_numerator.is_zero() {
            break;
        }
        let step = residual
            .checked_div(&slope_numerator)?
            .checked_mul(&current.checked_sub(&previous)?)?;
        if step.is_zero() {
            break;
        }
        previous = current;
        current = previous.checked_sub(&step)?;
        old_residual = Some(residual);

        // A repeated pair determines the entire future orbit. Brent checkpoints
        // detect cycles in constant space without extra fraction evaluations.
        if previous == checkpoint.0 && current == checkpoint.1 {
            break;
        }
        if steps.is_power_of_two() {
            checkpoint = (previous.clone(), current.clone());
        }
    }
    Err(SpectrumError::RootNotConverged)
}

/// The positive-real Schwarzschild gravitational fundamental (`s = -2`,
/// `ell = 2`, `n = 0`), in units `w = M*omega`.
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
        check_cancelled().map_err(NumericEvaluationError::from)?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distant_seeds_converge_beyond_twenty_four_steps() -> Result<(), SpectrumError> {
        let precision = BinaryPrecision::new(160)?;
        let first = HighPrecisionComplex::new(
            HighPrecisionReal::from_integer(&10000.into(), precision)?,
            HighPrecisionReal::from_integer(&(-2500).into(), precision)?,
        )?;
        let second = first.checked_add(&first)?;
        let limited = LeaverRootLimits::default().with_max_steps(24);
        assert!(matches!(
            schwarzschild_leaver_root_with_limits(
                -2,
                2,
                first.clone(),
                second.clone(),
                512,
                limited
            ),
            Err(SpectrumError::RootNotConverged)
        ));
        let root = schwarzschild_leaver_root(-2, 2, first.clone(), second.clone(), 512)?;
        let budgeted = schwarzschild_leaver_root_with_limits(
            -2,
            2,
            first.clone(),
            second,
            512,
            limited.with_max_steps(64),
        )?;
        assert_eq!(budgeted, root);
        assert!((root.real().to_f64().unwrap() - 0.373_671_684_418_041_8).abs() < 5e-14);
        assert!((root.imaginary().to_f64().unwrap() + 0.088_962_315_688_935_7).abs() < 5e-14);
        let checked = schwarzschild_leaver_root_with_limits(
            -2,
            2,
            first,
            root.clone(),
            512,
            limited.with_max_steps(0),
        )?;
        assert_eq!(checked, root);
        Ok(())
    }

    #[test]
    fn cancellation_interrupts_the_fraction() -> Result<(), SpectrumError> {
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        let seed = HighPrecisionComplex::zero(BinaryPrecision::new(80)?);
        let result = symrs_core::with_cancellation(&token, || {
            schwarzschild_leaver_residual(-2, 2, &seed, u32::MAX)
        });
        assert!(matches!(
            result,
            Err(SpectrumError::Evaluation(
                NumericEvaluationError::Cancelled(_)
            ))
        ));
        Ok(())
    }
}
