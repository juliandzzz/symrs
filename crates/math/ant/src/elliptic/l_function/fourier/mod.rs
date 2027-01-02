//! Exact Euler coefficients and the verified Fricke sign.

use num_traits::Signed;
use std::collections::BTreeMap;
use symrs_algebra::ball::RealBall;
use symrs_core::check_cancelled;

use super::super::{LocalReduction, PointCountLimits, WeierstrassCurve};
use crate::{AntError, Result};

pub(super) fn verified_root_number(
    curve: &WeierstrassCurve,
    bad: &BTreeMap<u64, LocalReduction>,
    rate: &RealBall,
    tolerance: &RealBall,
    max_terms: usize,
) -> Result<i8> {
    let gs = [(5, 4), (3, 2)];
    let min_rate = rate.mul_int(2).div_int(3)?.neg().exp()?;
    let n = term_count(&min_rate, tolerance, max_terms)?;
    let coefficients = dirichlet_coefficients(curve, bad, n)?;
    let mut signs = [0; 2];
    for ((num, den), sign) in gs.into_iter().zip(&mut signs) {
        let theta = |u: i64, v: i64| -> Result<RealBall> {
            let q = rate.mul_int(-u).div_int(v)?.exp()?;
            Ok(evaluate_fourier(&q, &coefficients, false)?.widen(tolerance))
        };
        let first = theta(num, den)?;
        let second = theta(den, num)?.mul_int(den * den).div_int(num * num)?;
        *sign = match (
            first.sub(&second).contains_zero(),
            first.add(&second).contains_zero(),
        ) {
            (true, false) => 1,
            (false, true) => -1,
            _ => {
                return Err(AntError::ResourceLimit(
                    "elliptic functional-equation sign is unresolved",
                ));
            }
        };
    }
    let local = bad.values().try_fold(-1, |sign, r| {
        r.split_multiplicative
            .map(|split| if split { -sign } else { sign })
    });
    if signs[0] != signs[1] || local.is_some_and(|sign| sign != signs[0]) {
        return Err(AntError::Arithmetic(
            "elliptic functional-equation sign mismatch",
        ));
    }
    Ok(signs[0])
}

pub(super) fn evaluate_fourier(q: &RealBall, a: &[i128], divide_by_n: bool) -> Result<RealBall> {
    let mut sum = RealBall::zero(q.precision());
    for (n, &an) in a.iter().enumerate().skip(1).rev() {
        check_cancelled()?;
        let mut coefficient = RealBall::from_integer(an, q.precision());
        if divide_by_n {
            coefficient = coefficient.div_int(n)?;
        }
        sum = sum.add(&coefficient).mul(q);
    }
    Ok(sum)
}

const COEFFICIENT_OVERFLOW: AntError =
    AntError::ResourceLimit("elliptic Fourier coefficient overflow");

pub(super) fn dirichlet_coefficients(
    curve: &WeierstrassCurve,
    bad: &BTreeMap<u64, LocalReduction>,
    n: usize,
) -> Result<Vec<i128>> {
    check_cancelled()?;
    let allocation = AntError::ResourceLimit("elliptic coefficient allocation");
    let len = n.checked_add(1).ok_or_else(|| allocation.clone())?;
    let mut smallest = Vec::new();
    let mut a = Vec::new();
    smallest
        .try_reserve_exact(len)
        .map_err(|_| allocation.clone())?;
    a.try_reserve_exact(len).map_err(|_| allocation)?;
    smallest.resize(len, 0);
    a.resize(len, 0);
    a[1] = 1;
    for p in 2..=n {
        check_cancelled()?;
        if smallest[p] != 0 {
            continue;
        }
        for j in (p..=n).step_by(p) {
            check_cancelled()?;
            if smallest[j] == 0 {
                smallest[j] = p;
            }
        }
        let prime =
            u64::try_from(p).map_err(|_| AntError::ResourceLimit("elliptic coefficient prime"))?;
        let good = !bad.contains_key(&prime);
        let trace =
            curve.frobenius_trace(prime, PointCountLimits::default().with_max_prime(prime))?;
        let (mut current, mut last, mut power) = (trace, 1, p);
        loop {
            a[power] = current;
            if power > n / p {
                break;
            }
            let correction = if good {
                i128::from(prime)
                    .checked_mul(last)
                    .ok_or(COEFFICIENT_OVERFLOW)?
            } else {
                0
            };
            let next = trace
                .checked_mul(current)
                .and_then(|v| v.checked_sub(correction))
                .ok_or(COEFFICIENT_OVERFLOW)?;
            (last, current) = (current, next);
            power *= p;
        }
    }
    for j in 2..=n {
        check_cancelled()?;
        let p = smallest[j];
        let mut m = j / p;
        while m.is_multiple_of(p) {
            m /= p;
        }
        if m > 1 {
            a[j] = a[j / m].checked_mul(a[m]).ok_or(COEFFICIENT_OVERFLOW)?;
        }
    }
    Ok(a)
}

pub(super) fn term_count(q: &RealBall, tolerance: &RealBall, cap: usize) -> Result<usize> {
    let one = RealBall::one(q.precision());
    if q.upper() >= one.lower() {
        return Err(AntError::ResourceLimit(
            "elliptic L-function exponential rate",
        ));
    }
    let target = tolerance.mul(&one.sub(q).checked_pow_u32(2)?).lower();
    if !target.is_positive() {
        return Err(AntError::ResourceLimit("elliptic Fourier tail precision"));
    }
    let small = |n: usize| -> Result<bool> {
        check_cancelled()?;
        let exponent = n
            .checked_add(1)
            .ok_or(AntError::ResourceLimit("elliptic Fourier exponent"))?;
        Ok(q.checked_pow_usize(exponent)?
            .mul_int(exponent)
            .mul_int(2)
            .upper()
            < target)
    };
    // Bracket the required cutoff before bisecting, even when the cap is usize::MAX.
    let mut lo = 1;
    let mut hi = 1.min(cap);
    while hi == 0 || !small(hi)? {
        if hi == cap {
            return Err(AntError::ResourceLimit(
                "elliptic L-function coefficient cutoff",
            ));
        }
        lo = hi + 1;
        hi += hi.min(cap - hi);
    }
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if small(mid)? {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    Ok(lo)
}
