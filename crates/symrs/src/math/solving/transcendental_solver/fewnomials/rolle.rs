//! One-dimensional Rolle reduction and interval Newton contraction.

use num_bigint::BigUint;
use num_traits::{One, Zero};
use symrs_algebra::ball::{Error, RealBall, Result, certify_unique_root_1d, interval_newton_step};
use symrs_core::check_cancelled;

use super::model::{Equation, FewnomialTerm};

/// Upper bound on the number of positive real zeros, including multiplicity.
/// `None` denotes the identically zero sum after exact like-term collection.
///
/// With `k` terms, divide by the first nonvanishing monomial-exponential
/// factor and differentiate. If the polynomial multipliers have degree at
/// most `d`, then `d+1` derivatives eliminate the first multiplier. Clearing
/// powers of `x` leaves degrees at most `2d+1`. Rolle thus costs at most
/// `1+2+...+2^(k-2)` zeros plus the degree `2^(k-1)-1` of the last multiplier.
/// Common powers or rates reduce to the `k-1` exponential Chebyshev bound.
///
/// # Errors
/// Returns a dimension error for non-scalar terms and propagates cancellation.
pub fn khovanskii_rolle_bound(terms: &[FewnomialTerm]) -> Result<Option<BigUint>> {
    check_cancelled()?;
    let sum = Equation::canonical(terms, 1)?;
    let support = sum.terms();
    let Some(first) = support.first() else {
        return Ok(None);
    };
    if support.iter().all(|term| term.powers == first.powers)
        || support.iter().all(|term| term.rates == first.rates)
    {
        return Ok(Some(BigUint::from(support.len() - 1)));
    }
    let general = (BigUint::one() << support.len()) - 2u8;
    // For polynomial multipliers, (D-b)^(degree+1) eliminates rate b
    // without raising the degrees of the remaining multipliers.
    let minimum = support
        .iter()
        .map(|term| &term.powers[0])
        .min()
        .expect("nonempty support");
    let mut dimension = BigUint::zero();
    for group in support.chunk_by(|a, b| a.rates == b.rates) {
        check_cancelled()?;
        let mut degree = BigUint::zero();
        for term in group {
            let exponent = &term.powers[0] - minimum;
            if !exponent.is_integer() {
                return Ok(Some(general));
            }
            degree = degree.max(exponent.numer().magnitude().clone());
        }
        dimension += degree + 1u8;
    }
    Ok(Some(general.min(dimension - 1u8)))
}

pub(super) enum ScalarStep {
    Empty,
    Unique(RealBall),
    Possible(RealBall),
}

pub(super) fn contract(f: &Equation, derivative: &Equation, x: &RealBall) -> Result<ScalarStep> {
    let region = std::slice::from_ref(x);
    if !f.evaluate(region)?.contains_zero() {
        return Ok(ScalarStep::Empty);
    }
    let slope = derivative.evaluate(region)?;
    let mut candidate = x.clone();
    if !slope.contains_zero() {
        let center = RealBall::from_rational(x.midpoint(), x.precision());
        let value = f.evaluate(&[center])?;
        match certify_unique_root_1d(x, |_| Ok(value.clone()), |_| Ok(slope.clone())) {
            Ok(image) => return Ok(ScalarStep::Unique(image)),
            Err(Error::NoCertificate) => {}
            Err(error) => return Err(error),
        }
        let image = interval_newton_step(x, &value, &slope)?;
        let Some(intersection) = x.intersect(&image) else {
            return Ok(ScalarStep::Empty);
        };
        candidate = intersection;
    } else if !excludes_zero(derivative, x)? {
        return Ok(ScalarStep::Possible(candidate));
    }
    // A strict derivative sign plus IVT also handles roots at closed ends,
    // where strict interior inclusion cannot succeed.
    let left = RealBall::from_rational(&x.lower(), x.precision());
    let right = RealBall::from_rational(&x.upper(), x.precision());
    let a = f.evaluate(std::slice::from_ref(&left))?;
    let b = f.evaluate(std::slice::from_ref(&right))?;
    if a.is_exact_zero() {
        return Ok(ScalarStep::Unique(left));
    }
    if b.is_exact_zero() {
        return Ok(ScalarStep::Unique(right));
    }
    if a.contains_zero() || b.contains_zero() {
        return Ok(ScalarStep::Possible(candidate));
    }
    if a.is_strictly_positive() == b.is_strictly_positive() {
        return Ok(ScalarStep::Empty);
    }
    Ok(ScalarStep::Unique(candidate))
}

/// Every normalized derivative has the same zeros as its unscaled version.
/// Equal strict endpoint signs and a zero-free next derivative exclude zeros
/// by Rolle. Switch to spatial subdivision rather than growing the support.
fn excludes_zero(derivative: &Equation, x: &RealBall) -> Result<bool> {
    let region = std::slice::from_ref(x);
    let mut sum = Equation::new(derivative.terms(), region)?;
    loop {
        check_cancelled()?;
        if sum.terms().is_empty() {
            return Ok(false);
        }
        if !sum.evaluate(region)?.contains_zero() {
            return Ok(true);
        }
        let a = sum.evaluate(&[RealBall::from_rational(&x.lower(), x.precision())])?;
        let b = sum.evaluate(&[RealBall::from_rational(&x.upper(), x.precision())])?;
        if a.contains_zero()
            || b.contains_zero()
            || a.is_strictly_positive() != b.is_strictly_positive()
        {
            return Ok(false);
        }
        let next = sum.partial(0)?;
        if next.terms().is_empty() {
            return Ok(true);
        }
        if next.terms().len() >= sum.terms().len() {
            return Ok(!next.evaluate(region)?.contains_zero());
        }
        sum = Equation::new(next.terms(), region)?;
    }
}
