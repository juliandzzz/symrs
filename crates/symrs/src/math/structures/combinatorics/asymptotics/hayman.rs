use std::f64::consts::TAU;

use thiserror::Error;

const MAX_EXACT_BINARY64_DEGREE: u64 = 1 << f64::MANTISSA_DIGITS;

/// Input or range errors in a conditional Hayman estimate.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum HaymanError {
    /// The degree must be positive and within the binary64 consecutive-integer range.
    #[error("degree must be in 1..={MAX_EXACT_BINARY64_DEGREE}")]
    Degree,
    /// The saddle radius is not finite and positive.
    #[error("saddle radius must be positive and finite")]
    Radius,
    /// The logarithm of the generating function's value is not finite.
    #[error("logarithm of the generating function value must be finite")]
    LogValue,
    /// The saddle variance is not finite and positive.
    #[error("saddle variance must be positive and finite")]
    Variance,
}

/// Returns the logarithm of the leading Hayman estimate for `[z^degree] F(z)`.
///
/// Supply the positive saddle `r` for `a(r) = degree`, where `a(r) = r F'(r)/F(r)`,
/// `log_value = log F(r)`, and `variance = b(r) = r a'(r)`. The estimate is
/// `F(r) r^(-degree) / sqrt(2 pi b(r))`. For an EGF, this estimates the
/// Taylor coefficient, not the underlying count: the count scale includes `degree!`.
///
/// This is conditional on Hayman admissibility. In the following sufficient
/// form, `F` is analytic in its disk of convergence, `F(r) > 0` eventually,
/// and `a(r), b(r) -> +infinity` as `r` tends to the radius of convergence.
/// There is an angular cutoff `delta(r) -> 0` such that:
///
/// - `delta(r) sqrt(b(r)) -> infinity`;
/// - for `|theta| <= delta(r)`, the ratio of `F(r exp(i theta))` to
///   `F(r) exp(i theta a(r) - theta^2 b(r)/2)` tends uniformly to 1;
/// - for `delta(r) <= |theta| <= pi`, `sqrt(b(r)) |F(r exp(i theta))| / F(r)`
///   tends uniformly to 0.
///
/// With those assumptions, the coefficient divided by the estimate tends to
/// 1 at saddles approaching the radius of convergence. The routine neither
/// solves the saddle equation nor verifies it or the analytic assumptions.
/// It does not bound the finite-degree relative error.
///
/// # Errors
/// Rejects degree zero and degrees above `2^53`, nonfinite inputs, and a
/// nonpositive radius or variance.
pub fn hayman_log_coefficient(
    degree: u64,
    radius: f64,
    log_value: f64,
    variance: f64,
) -> Result<f64, HaymanError> {
    if !(1..=MAX_EXACT_BINARY64_DEGREE).contains(&degree) {
        return Err(HaymanError::Degree);
    }
    if !radius.is_finite() || radius <= 0.0 {
        return Err(HaymanError::Radius);
    }
    if !log_value.is_finite() {
        return Err(HaymanError::LogValue);
    }
    if !variance.is_finite() || variance <= 0.0 {
        return Err(HaymanError::Variance);
    }

    let degree = degree as f64;
    Ok((-degree).mul_add(radius.ln(), log_value) - 0.5 * (TAU.ln() + variance.ln()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exponential_saddle_has_stirling_scale() {
        // F(z)=exp(z): r=n, log F(r)=n and b(r)=n. The exact coefficient is 1/n!.
        for degree in [100_u32, 1_000] {
            let n = f64::from(degree);
            let estimate = hayman_log_coefficient(degree.into(), n, n, n).unwrap();
            let exact = -(1..=degree).map(|k| f64::from(k).ln()).sum::<f64>();
            let log_error = estimate - exact;
            assert!(log_error > 0.0);
            assert!((n * log_error - 1.0 / 12.0).abs() < 3e-7);
        }
    }

    #[test]
    fn invalid_numeric_inputs_are_rejected() {
        for degree in [0, MAX_EXACT_BINARY64_DEGREE + 1] {
            assert_eq!(
                hayman_log_coefficient(degree, 1.0, 0.0, 1.0),
                Err(HaymanError::Degree)
            );
        }
        assert_eq!(
            hayman_log_coefficient(1, f64::NAN, 1.0, 1.0),
            Err(HaymanError::Radius)
        );
        assert_eq!(
            hayman_log_coefficient(1, 1.0, f64::INFINITY, 1.0),
            Err(HaymanError::LogValue)
        );
        assert_eq!(
            hayman_log_coefficient(1, 1.0, 1.0, 0.0),
            Err(HaymanError::Variance)
        );
    }
}
