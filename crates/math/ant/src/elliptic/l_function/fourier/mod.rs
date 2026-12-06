//! Exact Euler coefficients and the verified Fricke sign.

use std::collections::BTreeMap;

use super::super::{LocalReduction, PointCountLimits, WeierstrassCurve, enclosure::Ball};
use crate::{AntError, Result};

pub(super) fn verified_root_number(
    curve: &WeierstrassCurve,
    bad: &BTreeMap<u64, LocalReduction>,
    rate: &Ball,
    tolerance: &Ball,
    max_terms: usize,
) -> Result<i8> {
    let gs = [(5, 4), (3, 2)];
    let min_rate = rate.mul_int(2).div_int(3).neg().exp_negative();
    let n = term_count(&min_rate, tolerance, max_terms)?;
    let coefficients = dirichlet_coefficients(curve, bad, n)?;
    let mut signs = [0; 2];
    for ((num, den), sign) in gs.into_iter().zip(&mut signs) {
        let theta = |u: i64, v: i64| {
            evaluate_fourier(
                &rate.mul_int(-u).div_int(v).exp_negative(),
                &coefficients,
                false,
            )
            .widen(tolerance)
        };
        let first = theta(num, den);
        let second = theta(den, num).mul_int(den * den).div_int(num * num);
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

pub(super) fn evaluate_fourier(q: &Ball, a: &[i128], divide_by_n: bool) -> Ball {
    a.iter()
        .enumerate()
        .skip(1)
        .rev()
        .fold(Ball::integer(0, q.precision()), |acc, (n, &an)| {
            let coefficient = Ball::integer(an, q.precision());
            let coefficient = if divide_by_n {
                coefficient.div_int(n)
            } else {
                coefficient
            };
            acc.add(&coefficient).mul(q)
        })
}

pub(super) fn dirichlet_coefficients(
    curve: &WeierstrassCurve,
    bad: &BTreeMap<u64, LocalReduction>,
    n: usize,
) -> Result<Vec<i128>> {
    let mut smallest = vec![0; n + 1];
    let mut a = vec![0; n + 1];
    a[1] = 1;
    for p in 2..=n {
        if smallest[p] != 0 {
            continue;
        }
        for j in (p..=n).step_by(p) {
            if smallest[j] == 0 {
                smallest[j] = p;
            }
        }
        let good = !bad.contains_key(&(p as u64));
        let trace = curve.frobenius_trace(p as u64, PointCountLimits::default())?;
        let (mut current, mut last, mut power) = (trace, 1, p);
        loop {
            a[power] = current;
            if power > n / p {
                break;
            }
            (last, current) = (
                current,
                trace * current - if good { (p as i128) * last } else { 0 },
            );
            power *= p;
        }
    }
    for j in 2..=n {
        let p = smallest[j];
        let mut m = j / p;
        while m.is_multiple_of(p) {
            m /= p;
        }
        if m > 1 {
            a[j] = a[j / m] * a[m];
        }
    }
    Ok(a)
}

pub(super) fn term_count(q: &Ball, tolerance: &Ball, cap: usize) -> Result<usize> {
    let one = Ball::integer(1, q.precision());
    if !q.below(&one) {
        return Err(AntError::ResourceLimit(
            "elliptic L-function exponential rate",
        ));
    }
    let bound = q.pow(0).sub(q).pow(2);
    let small = |n: usize| {
        q.pow(n + 1)
            .mul_int(2 * (n + 1))
            .below(&tolerance.mul(&bound))
    };
    if !small(cap) {
        return Err(AntError::ResourceLimit(
            "elliptic L-function coefficient cutoff",
        ));
    }
    let mut lo = 1;
    let mut hi = cap;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if small(mid) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    Ok(lo)
}
