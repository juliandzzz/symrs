use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::UniPolynomial;
use symrs_algebra::ball::RealBall;
use symrs_algebra::high_precision::BinaryPrecision;
use symrs_core::check_cancelled;

use super::super::{WeierstrassCurve, enclosure::isolated_root};
use crate::{AntError, Result};

pub(super) fn real_period(
    curve: &WeierstrassCurve,
    precision: BinaryPrecision,
) -> Result<RealBall> {
    let b = curve.invariants();
    let a = -&b.c4 / BigInt::from(48);
    let c = -&b.c6 / BigInt::from(864);
    let bound = a.abs().max(c.abs()) + BigRational::one();
    let cubic =
        UniPolynomial::from_coefficients([c, a.clone(), BigRational::zero(), BigRational::one()]);
    let pi = RealBall::pi(precision)?;
    if b.discriminant.is_positive() {
        let critical = RealBall::from_rational(&(-&a / BigInt::from(3)), precision).sqrt()?;
        let point = critical.lower();
        if !cubic.evaluate(&(-&point)).is_positive() || !cubic.evaluate(&point).is_negative() {
            return Err(AntError::ResourceLimit("isolating real period roots"));
        }
        let e1 = isolated_root(&cubic, -&bound, -&point, precision)?;
        let e2 = isolated_root(&cubic, -&point, point.clone(), precision)?;
        let e3 = isolated_root(&cubic, point, bound, precision)?;
        Ok(pi
            .mul_int(2)
            .div(&agm(e3.sub(&e1).sqrt()?, e3.sub(&e2).sqrt()?)?)?)
    } else {
        let e = isolated_root(&cubic, -&bound, bound, precision)?;
        let radius = e
            .checked_pow_u32(2)?
            .mul_int(3)
            .add(&RealBall::from_rational(&a, precision))
            .sqrt()?;
        let x = radius.sqrt()?;
        let y = radius.mul_int(2).add(&e.mul_int(3)).div_int(4)?.sqrt()?;
        Ok(pi.div(&agm(x, y)?)?)
    }
}

fn agm(mut a: RealBall, mut b: RealBall) -> Result<RealBall> {
    let precision = a.precision();
    for _ in 0..(2 * precision.bits().ilog2() + 4) {
        check_cancelled()?;
        (a, b) = (a.add(&b).div_int(2)?, a.mul(&b).sqrt()?);
    }
    Ok(a.hull(&b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs_core::{CancellationToken, Cancelled, with_cancellation};

    #[test]
    fn real_period_preserves_root_refinement_cancellation() {
        let curve = WeierstrassCurve::from_integers([0, 0, 0, -1, 0]).unwrap();
        let precision = BinaryPrecision::new(80).unwrap();
        let token = CancellationToken::new();
        token.cancel();
        let error = with_cancellation(&token, || real_period(&curve, precision)).unwrap_err();
        assert_eq!(error, AntError::Cancelled(Cancelled::requested()));
    }
}
