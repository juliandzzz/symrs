//! Endpoint certificates for the principal real inverse of `w * exp(w)`.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use super::{Error, RealBall, Result};
use crate::high_precision::{BinaryPrecision, MAX_BINARY_PRECISION_BITS};

/// Encloses the principal real Lambert W function (ProductLog). The entire
/// input must be certified to lie in `[-1/e, ∞)`; an unresolved comparison
/// with the branch point fails closed.
pub(super) fn enclose(value: &RealBall) -> Result<RealBall> {
    let (lo, hi) = value.elementary_endpoints()?;
    let precision = value.precision();
    // At the branch point a change in w has only a quadratic effect on w*exp(w).
    let work = BinaryPrecision::new((2 * precision.bits() + 16).min(MAX_BINARY_PRECISION_BITS))
        .expect("ProductLog working precision is within the binary precision bounds");
    let branch = if lo.is_negative() {
        let branch = RealBall::one(work).neg().exp()?.neg();
        if lo < branch.upper() {
            return Err(Error::Domain(
                "could not establish the principal ProductLog domain",
            ));
        }
        Some(branch.lower())
    } else {
        None
    };
    // w*exp(w) is strictly increasing on [-1, infinity).
    let (lower, upper) = product_log_point(&lo, branch.as_ref(), precision, work)?;
    let upper = if lo == hi {
        upper
    } else {
        product_log_point(&hi, branch.as_ref(), precision, work)?.1
    };
    Ok(RealBall::outround(lower, upper, precision))
}

fn product_log_point(
    target: &BigRational,
    branch_lower: Option<&BigRational>,
    precision: BinaryPrecision,
    work: BinaryPrecision,
) -> Result<(BigRational, BigRational)> {
    if target.is_zero() {
        return Ok((BigRational::zero(), BigRational::zero()));
    }
    let one = BigRational::one();
    let (lo, hi) = if target.is_negative() {
        // For w in [-1, 0), w*exp(w) >= w.
        (-&one, target.clone())
    } else if target <= &one {
        // For w >= 0, w*exp(w) >= w.
        (BigRational::zero(), target.clone())
    } else {
        // At w >= max(1, ln(target)), w*exp(w) >= target.
        let log = RealBall::from_rational(target, work).ln()?;
        (BigRational::zero(), log.upper().max(one))
    };
    let initial = if let Some(branch) = branch_lower.filter(|_| target.is_negative()) {
        // On the principal branch f'(w) >= (1 + w)/3 since e < 3.
        let delta = (target - branch) * BigInt::from(6);
        let span = RealBall::from_rational(&delta, work).sqrt()?.upper();
        (&lo + span).min(hi.clone())
    } else {
        hi.clone()
    };
    let estimate = newton_estimate(target, &lo, &hi, initial, work)?;
    certify_endpoints(target, &estimate, lo, hi, precision, work)
}

fn newton_estimate(
    target: &BigRational,
    lo: &BigRational,
    hi: &BigRational,
    mut w: BigRational,
    work: BinaryPrecision,
) -> Result<BigRational> {
    // The rounded iterations only propose candidates; no comparison uses them as evidence.
    for _ in 0..32 {
        let shifted = BigRational::one() + &w;
        if shifted.is_zero() {
            break;
        }
        let exponential = RealBall::from_rational(&w, work).exp()?;
        let next = &w - (&w - target / exponential.midpoint()) / shifted;
        let next = RealBall::outround(next.clone(), next, work)
            .midpoint()
            .clone()
            .clamp(lo.clone(), hi.clone());
        if next == w {
            break;
        }
        w = next;
    }
    Ok(w)
}

fn certify_endpoints(
    target: &BigRational,
    estimate: &BigRational,
    mut lo: BigRational,
    mut hi: BigRational,
    precision: BinaryPrecision,
    work: BinaryPrecision,
) -> Result<(BigRational, BigRational)> {
    let mut bits = precision.bits();
    let mut growth = 1;
    loop {
        let radius = BigRational::new(BigInt::one(), BigInt::one() << bits);
        let left = estimate - &radius;
        let right = estimate + radius;
        let mut lower_certified = left <= lo;
        let mut upper_certified = right >= hi;
        if !lower_certified && image(&left, work)?.upper() <= *target {
            lo = left;
            lower_certified = true;
        }
        if !upper_certified && image(&right, work)?.lower() >= *target {
            hi = right;
            upper_certified = true;
        }
        if (lower_certified && upper_certified) || bits == 0 {
            return Ok((lo, hi));
        }
        bits = bits.saturating_sub(growth);
        growth *= 2;
    }
}

fn image(w: &BigRational, work: BinaryPrecision) -> Result<RealBall> {
    let point = RealBall::from_rational(w, work);
    Ok(point.mul(&point.exp()?))
}
