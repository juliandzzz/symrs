//! Jacobi elliptic functions from the descending Landen transformation.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::{linear::CanonicalRing, series::product_coefficient};

use crate::{AntError, Result};

/// The three Jacobi elliptic functions of a real argument and real parameter.
///
/// The second argument is the parameter `m`, not the modulus `sqrt(m)`.
/// Returns `(sn(u|m), cn(u|m), dn(u|m))` in double precision.
pub fn jacobi(u: f64, m: f64) -> Result<(f64, f64, f64)> {
    if !u.is_finite() || !m.is_finite() {
        return Err(AntError::InvalidInput(
            "nonfinite Jacobi argument or parameter",
        ));
    }
    if m == 1.0 {
        return Ok((u.tanh(), u.cosh().recip(), u.cosh().recip()));
    }
    if m == 0.0 {
        return Ok((u.sin(), u.cos(), 1.0));
    }
    if m < 0.0 {
        let scale = (1.0 - m).sqrt();
        let (sn, cn, dn) = landen(u, scale, scale.recip());
        return Ok((sn / dn / scale, cn / dn, dn.recip()));
    }
    if m > 1.0 {
        let scale = m.sqrt();
        let (sn, cn, dn) = landen(u, scale, ((m - 1.0) / m).sqrt());
        return Ok((sn / scale, dn, cn));
    }
    Ok(landen(u, 1.0, (1.0 - m).sqrt()))
}

/// Ordinary Taylor coefficients at zero of `(sn, cn, dn)` through `degree`.
/// Uses the exact differential system `(sn', cn', dn') = (cn·dn, -sn·dn, -m·sn·cn)`.
pub fn jacobi_taylor(m: &BigRational, degree: usize) -> Result<[Vec<BigRational>; 3]> {
    if m.denom().is_zero() {
        return Err(AntError::InvalidInput(
            "zero denominator in Jacobi parameter",
        ));
    }
    if degree > 512 || m.numer().bits().max(m.denom().bits()) > 128 {
        return Err(AntError::ResourceLimit(
            "Jacobi Taylor degree or parameter size",
        ));
    }
    let m = BigRational::new(m.numer().clone(), m.denom().clone());
    let (mut sn, mut cn, mut dn) = (
        vec![BigRational::zero()],
        vec![BigRational::one()],
        vec![BigRational::one()],
    );
    for n in 0..degree {
        let k = BigInt::from(n + 1);
        let ds = product_coefficient(&cn, &dn, n, &CanonicalRing)? / &k;
        let dc = -product_coefficient(&sn, &dn, n, &CanonicalRing)? / &k;
        let dd = -&m * product_coefficient(&sn, &cn, n, &CanonicalRing)? / k;
        sn.push(ds);
        cn.push(dc);
        dn.push(dd);
    }
    Ok([sn, cn, dn])
}

fn landen(u: f64, scale: f64, complement: f64) -> (f64, f64, f64) {
    let mut a = 1.0;
    let mut b = complement;
    let mut corrections = Vec::new();
    while (a - b).abs() > f64::EPSILON * a {
        let next_a = (a + b) * 0.5;
        corrections.push((a - b) * 0.5 / next_a);
        b = (a * b).sqrt();
        a = next_a;
    }
    let period = 2.0 * std::f64::consts::PI / a / scale;
    let mut phi = ((u % period) * scale) * a * 2.0_f64.powi(corrections.len() as i32);
    for correction in corrections.into_iter().rev() {
        phi = (phi + (correction * phi.sin()).asin()) * 0.5;
    }
    let (sn, cn) = phi.sin_cos();
    (sn, cn, cn.hypot(complement * sn))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancelled_jacobi_series_returns_the_cancellation_reason() {
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        let result =
            symrs_core::with_cancellation(&token, || jacobi_taylor(&BigRational::one(), 12));
        assert_eq!(
            result,
            Err(AntError::Cancelled(symrs_core::Cancelled::requested()))
        );
    }

    #[test]
    fn real_values_match_reference_and_identities() {
        let (s, c, d) = jacobi(1.0, 0.5).unwrap();
        assert!((s - 0.803_001_824_895_643_9).abs() < 2e-15);
        assert!((c - 0.595_976_567_672_140_7).abs() < 2e-15);
        assert!((d - 0.823_161_001_631_596_3).abs() < 2e-15);
        for m in [-12.0, -0.5, 0.0, 0.1, 0.99, 1.0, 2.0, 4.0] {
            let (s, c, d) = jacobi(-1.7, m).unwrap();
            assert!((s * s + c * c - 1.0).abs() < 2e-15);
            assert!((d * d + m * s * s - 1.0).abs() < 4e-15);
        }
    }

    #[test]
    fn rejects_a_zero_denominator() {
        let malformed = BigRational::new_raw(1.into(), 0.into());
        assert!(matches!(
            jacobi_taylor(&malformed, 3),
            Err(AntError::InvalidInput(_))
        ));
    }

    #[test]
    fn exact_taylor_identities_are_verified_coefficientwise() {
        let m = BigRational::new(1.into(), 2.into());
        let [sn, cn, dn] = jacobi_taylor(&m, 12).unwrap();
        assert_eq!(sn[3], BigRational::new((-1).into(), 4.into()));
        for n in 0..=12 {
            let constant = BigRational::from_integer(i32::from(n == 0).into());
            let sn2 = product_coefficient(&sn, &sn, n, &CanonicalRing).unwrap();
            assert_eq!(
                &sn2 + product_coefficient(&cn, &cn, n, &CanonicalRing).unwrap(),
                constant
            );
            assert_eq!(
                &m * sn2 + product_coefficient(&dn, &dn, n, &CanonicalRing).unwrap(),
                constant
            );
        }
    }
}
