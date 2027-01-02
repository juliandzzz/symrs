//! Certified real inverses of `w * exp(w)` on either side of -1.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use super::{Error, RealBall, Result};
use crate::ball::dyadic::GUARD_BITS;
use crate::high_precision::{BinaryPrecision, MAX_BINARY_PRECISION_BITS};

impl RealBall {
    /// Encloses Lambert W (ProductLog) on branch `0` for `x >= -1/e`, or
    /// on branch `-1` for `-1/e <= x < 0`.
    ///
    /// # Errors
    /// Returns a domain error if the branch is unsupported or the entire input
    /// cannot be certified in its domain. Propagates arithmetic limits and cancellation.
    pub fn product_log(&self, branch: i32) -> Result<Self> {
        symrs_core::check_cancelled()?;
        let (lo, hi) = self.elementary_endpoints()?;
        let (first, last) = match branch {
            0 => (lo, hi),
            // W_-1 is decreasing and has a pole at zero.
            -1 if hi.is_negative() => (hi, lo),
            -1 => {
                return Err(Error::Domain(
                    "ProductLog branch -1 requires negative input",
                ));
            }
            _ => return Err(Error::Domain("unsupported real ProductLog branch")),
        };
        let p = self.precision();
        let left = Self::product_log_point(&first, branch, p)?;
        if first == last {
            return Ok(left);
        }
        Self::from_bounds(
            left.lower(),
            Self::product_log_point(&last, branch, p)?.upper(),
            p,
        )
    }

    fn product_log_point(x: &BigRational, branch: i32, p: BinaryPrecision) -> Result<RealBall> {
        if x.is_zero() {
            return Ok(RealBall::zero(p));
        }
        let one = BigRational::one();
        // Only the inverse near -1/e loses up to half the working bits. Reserve
        // guard bits within the backend's precision range, never reducing p.
        let near_branch = x * BigInt::from(3) < -&one;
        let extra = if near_branch { p.bits() } else { 0 };
        let bits = p
            .bits()
            .checked_add(extra)
            .and_then(|b| b.checked_add(GUARD_BITS))
            .ok_or(Error::Limit("ProductLog working precision"))?;
        let work = BinaryPrecision::new(bits.min(MAX_BINARY_PRECISION_BITS))
            .map_err(|_| Error::Limit("ProductLog working precision"))?;
        let input = RealBall::from_rational(x, work);
        if branch == -1 || x > &one {
            // w + ln|w| is increasing and concave on both (-∞,-1] and (0,∞).
            // The log equation avoids underflow near 0- and overflow for large x.
            let log = input.abs().ln()?;
            let start = if branch == -1 {
                if log.upper() > -&one {
                    return Err(Error::Domain("could not establish the ProductLog domain"));
                }
                // For t = -1-w >= 0, d = t-ln(1+t) >= t²/(2+2t).
                let d = -log.lower() - &one;
                let square = &d * (&d + BigInt::from(2));
                -one - d - RealBall::from_rational(&square, work).sqrt()?.upper()
            } else {
                // exp(1/2)/2 < 1.
                one / BigInt::from(2)
            };
            log.solve_product_log(Equation::Logarithmic, start, p)
        } else {
            // w exp(w) is increasing and convex on [-1,∞). Here W(x) <= x.
            let start = if near_branch {
                let minimum = RealBall::one(work).neg().exp()?.neg();
                if x < &minimum.upper() {
                    return Err(Error::Domain("could not establish the ProductLog domain"));
                }
                // Integrate f'(w) >= (1+w)/3 from -1 to W(x).
                let square = (x - minimum.lower()) * BigInt::from(6);
                (RealBall::from_rational(&square, work).sqrt()?.upper() - one).min(x.clone())
            } else {
                x.clone()
            };
            input.solve_product_log(Equation::Exponential, start, p)
        }
    }

    fn solve_product_log(
        &self,
        equation: Equation,
        mut w: BigRational,
        p: BinaryPrecision,
    ) -> Result<Self> {
        let work = self.precision();
        let unit = BigRational::new(BigInt::one(), BigInt::one() << p.bits());
        let minus_one = -BigRational::one();
        loop {
            symrs_core::check_cancelled()?;
            let point = RealBall::from_rational(&w, work);
            let shifted = &w - &minus_one;
            // Newton only proposes points. A bound on the mean slope between
            // w and the root certifies the enclosure from the full residual.
            let (step, error) = match equation {
                Equation::Exponential => {
                    let exp = point.exp()?;
                    let residual = point.mul(&exp).sub(self);
                    // f'(s) >= (1+s)/3, so the mean is at least (1+w)/6.
                    let step = residual.midpoint() / exp.midpoint() / &shifted;
                    (step, residual.abs().upper() * BigInt::from(6) / shifted)
                }
                Equation::Logarithmic => {
                    let residual = point.add(&point.abs().ln()?).sub(self);
                    let inverse_slope = &w / shifted;
                    // On w < -1 the derivative 1+1/w is nonnegative and concave,
                    // so its mean is at least half its value at w. On w > 0 it exceeds 1.
                    let mut error = residual.abs().upper();
                    if w.is_negative() {
                        error *= &inverse_slope * BigInt::from(2);
                    }
                    (residual.midpoint() * inverse_slope, error)
                }
            };
            let next = &w - step;
            let next = RealBall::outround(next.clone(), next, work)
                .midpoint()
                .clone();
            // Exact iterates move monotonically from the chosen side. Stop also
            // when the working grid can no longer resolve a step on this branch.
            let advances = match equation {
                Equation::Exponential => next < w && next > minus_one,
                Equation::Logarithmic => next > w && (w.is_positive() || next < minus_one),
            };
            if error <= unit || !advances {
                let (lo, hi) = if w < minus_one {
                    (&w - &error, (&w + error).min(minus_one))
                } else {
                    ((&w - &error).max(minus_one), &w + error)
                };
                return Ok(RealBall::outround(lo, hi, p));
            }
            w = next;
        }
    }
}

enum Equation {
    Exponential,
    Logarithmic,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(n: i64, d: i64) -> BigRational {
        BigRational::new(n.into(), d.into())
    }

    #[test]
    fn product_log_reverses_the_interval_only_on_the_lower_branch() {
        let p = BinaryPrecision::new(128).unwrap();
        let proof = BinaryPrecision::new(240).unwrap();
        let x = RealBall::from_bounds(q(-1, 3), q(-1, 5), p).unwrap();
        let image = |w: BigRational| {
            let point = RealBall::from_rational(&w, proof);
            point.mul(&point.exp().unwrap())
        };
        let lower = x.product_log(-1).unwrap();
        assert_eq!(lower.precision(), p);
        assert!(lower.upper() < q(-1, 1));
        assert!(image(lower.lower()).lower() >= x.upper());
        assert!(image(lower.upper()).upper() <= x.lower());
        let main = x.product_log(0).unwrap();
        assert!(main.lower() > q(-1, 1));
        assert!(image(main.lower()).upper() <= x.lower());
        assert!(image(main.upper()).lower() >= x.upper());
    }

    #[test]
    fn product_log_certifies_both_branches_near_the_minimum() {
        let p = BinaryPrecision::new(192).unwrap();
        let proof = BinaryPrecision::new(384).unwrap();
        let minimum = RealBall::one(proof).neg().exp().unwrap().neg();
        let offset = BigRational::new(BigInt::one(), BigInt::one() << 240);
        let x = RealBall::from_rational(&(minimum.upper() + offset), p);
        for branch in [0, -1] {
            let w = x.product_log(branch).unwrap();
            assert!(w.width() < BigRational::new(BigInt::one(), BigInt::one() << 187));
            assert_eq!(w.lower() > q(-1, 1), branch == 0);
            assert_eq!(w.upper() < q(-1, 1), branch == -1);
            assert!(w.mul(&w.exp().unwrap()).encloses(&x));
        }
    }

    #[test]
    fn product_log_resolves_extreme_magnitudes_without_exponentiating_the_root() {
        let p = BinaryPrecision::new(128).unwrap();
        let large = BigRational::from_integer(BigInt::one() << 14000);
        for (branch, x) in [(0, large.clone()), (-1, -large.recip())] {
            let input = RealBall::from_rational(&x, p);
            let w = input.product_log(branch).unwrap();
            assert!(w.width() < BigRational::new(BigInt::one(), BigInt::one() << 123));
            assert!(
                w.add(&w.abs().ln().unwrap())
                    .overlaps(&input.abs().ln().unwrap())
            );
        }
    }

    #[test]
    fn product_log_rejects_crossings_poles_unsupported_branches_and_cancellation() {
        let p = BinaryPrecision::new(64).unwrap();
        let crossing = RealBall::from_bounds(q(-3, 8), q(-1, 4), p).unwrap();
        for branch in [0, -1] {
            assert!(matches!(
                crossing.product_log(branch),
                Err(Error::Domain(_))
            ));
        }
        let pole = RealBall::from_bounds(q(-1, 4), q(0, 1), p).unwrap();
        assert!(matches!(pole.product_log(-1), Err(Error::Domain(_))));
        assert!(matches!(pole.product_log(1), Err(Error::Domain(_))));
        assert_eq!(RealBall::zero(p).product_log(0).unwrap(), RealBall::zero(p));
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        let result = symrs_core::with_cancellation(&token, || pole.product_log(0));
        assert!(matches!(result, Err(Error::Cancelled(_))));
    }
}
