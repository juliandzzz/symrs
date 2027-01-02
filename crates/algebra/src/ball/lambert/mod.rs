//! Certified complex inverse of `w exp(w)`. Newton proposes the box; the
//! Krawczyk test proves existence uniformly over the input rectangle.
//!
//! Branch identification is separate. Write `u + iv = Log(z) + 2πik`.
//! For `v > 0`, a nonreal solution of `w + Log(w) = u + iv` has
//! `max(0, v-π) < y = Im(w) < v` and `Re(w) = y cot(v-y)`. On that
//! interval `y cot(v-y) + log(y/sin(v-y))` increases strictly: its
//! derivative times `y` is `(1 + y cot(v-y))² + y²`. Reflection gives
//! the negative half-plane. Thus the lifted argument specifies just one
//! nonreal root. At `|v| = π` this range starts at `u = -1`; for `u < -1`
//! the two real roots are distinguished by which side of -1 they occupy.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed};

use super::dyadic::GUARD_BITS;
use super::{ComplexBall, Error, KrawczykBox, RealBall, Result};
use crate::high_precision::{BinaryPrecision, MAX_BINARY_PRECISION_BITS};

impl ComplexBall {
    /// Encloses the standard branch `W_k(z)` of Lambert W on this rectangle.
    /// Negative real arguments use the limit from above. In particular,
    /// branches 0 and -1 are the two real inverses on `(-1/e, 0)`.
    ///
    /// # Errors
    /// Nonprincipal branches are singular at zero. Returns
    /// [`Error::NoCertificate`] if the box, branch or contraction cannot
    /// be proved, e.g. near a branch point or across a cut. Propagates
    /// backend limits and cancellation.
    pub fn lambert_w(&self, branch: i64) -> Result<Self> {
        symrs_core::check_cancelled()?;
        if branch != 0 && self.contains_zero() {
            return Err(Error::Domain("nonprincipal Lambert W is singular at zero"));
        }
        let precision = self.precision();
        let work = Self::lambert_precision(self, branch)?;
        if self.is_real() && (branch == 0 || (branch == -1 && self.real().is_strictly_negative())) {
            // The real solver handles whole monotone intervals, even when
            // no single contraction box can cover both endpoint inverses.
            let minimum = RealBall::one(work).neg().exp()?.neg();
            if self.real().lower() >= minimum.upper() {
                let k = if branch == 0 { 0 } else { -1 };
                return self.real().product_log(k).map(Self::from_real);
            }
        }
        // Preserve exact bounds: rounding before Log could erase a tiny
        // argument or move the lower lip of a cut onto the upper one.
        let z = self.lifted(work);

        let (chart, target, seed) = Self::lambert_chart(&z, branch)?;
        let root = Self::solve_lambert(chart, &target, seed)?;
        Ok(root.rounded(precision))
    }
}

#[derive(Clone, Copy)]
enum Chart {
    // w exp(w) = z: regular at zero and through (-1/e, 0).
    Origin,
    // w + Log(w) = Log(z) on the outer principal sheet.
    Principal,
    // w + Log(-w) = Log(z) + (2k - sign(k))πi, regular at real w < -1.
    Reflected(i64),
}

impl ComplexBall {
    fn lambert_chart(z: &Self, branch: i64) -> Result<(Chart, Self, Self)> {
        let p = z.precision();
        let one = Self::one(p);
        if branch == 0 && z.norm_squared().upper() <= BigInt::from(16).into() {
            // Padé seed in t = sqrt(2(1+ez)): -1 + t - t²/3 + ... .
            let d = one.add(&Self::e(p)?.mul(&Self::midpoint_ball(z)));
            let t = Self::midpoint_ball(&d.add(&d)).sqrt();
            let three = Self::from_real(RealBall::from_integer(3, p));
            let seed = t.div(&one.add(&t.div(&three)?))?.sub(&one);
            return Ok((Chart::Origin, z.clone(), Self::midpoint_ball(&seed)));
        }
        if z.contains_zero() {
            return Err(Error::NoCertificate);
        }
        let log = z.ln()?;
        let pi = RealBall::pi(p)?;
        let turns = BigInt::from(branch) * 2;
        let lifted = |n: BigInt| Self::new(log.real().clone(), log.imaginary().add(&pi.mul_int(n)));
        let (chart, target) = if branch == 0 {
            (Chart::Principal, log.clone())
        } else {
            (Chart::Reflected(branch), lifted(&turns - branch.signum()))
        };
        let offset = Self::midpoint_ball(&target.add(&one));
        if branch != 0 && offset.norm_squared().mul_int(4).upper() < BigRational::one() {
            // In the reflected chart, target + 1 = -(w+1)²/2 + O((w+1)³).
            let t = offset.add(&offset).neg().sqrt();
            return Ok((chart, target, Self::midpoint_ball(&one.add(&t).neg())));
        }
        let l = Self::midpoint_ball(&lifted(turns));
        if l.contains_zero() {
            return Err(Error::NoCertificate);
        }
        let correction = l.ln()?;
        let seed = l.sub(&correction).add(&correction.div(&l)?);
        Ok((chart, target, Self::midpoint_ball(&seed)))
    }

    fn solve_lambert(chart: Chart, target: &Self, mut w: Self) -> Result<Self> {
        let p = w.precision();
        let unit = BigRational::new(BigInt::one(), BigInt::one() << p.bits());
        let mut previous = None;
        loop {
            symrs_core::check_cancelled()?;
            let (value, derivative) = match chart {
                Chart::Origin => {
                    let exp = w.exp()?;
                    (w.mul(&exp), w.add(&Self::one(p)).mul(&exp))
                }
                Chart::Principal | Chart::Reflected(_) => {
                    if w.contains_zero() {
                        return Err(Error::NoCertificate);
                    }
                    let log = if matches!(chart, Chart::Principal) {
                        w.ln()?
                    } else {
                        w.neg().ln()?
                    };
                    (w.add(&log), Self::one(p).add(&w.recip()?))
                }
            };
            if derivative.contains_zero() {
                return Err(Error::NoCertificate);
            }
            let inverse = Self::midpoint_ball(&derivative.recip()?);
            let residual = value.sub(target);
            let step = inverse.mul(&residual);
            let length = step
                .real()
                .midpoint()
                .abs()
                .max(step.imaginary().midpoint().abs());
            // Stop at input/roundoff uncertainty or a stalled iteration.
            // Progress alone never establishes convergence.
            if step.contains_zero() || length <= unit || previous.is_some_and(|last| length >= last)
            {
                let radius = step
                    .real()
                    .abs()
                    .upper()
                    .max(step.imaginary().abs().upper());
                let radius = radius * BigInt::from(2) + unit * BigInt::from(4);
                let inflate = |x: &RealBall| {
                    RealBall::from_midpoint_radius(x.midpoint().clone(), radius.clone(), p)
                };
                let region = Self::new(inflate(w.real())?, inflate(w.imaginary())?);
                return Self::certify_lambert(chart, target, &region, &residual, &inverse);
            }
            previous = Some(length);
            w = Self::midpoint_ball(&w.sub(&step));
        }
    }

    fn certify_lambert(
        chart: Chart,
        target: &Self,
        region: &Self,
        residual: &Self,
        inverse: &Self,
    ) -> Result<Self> {
        let one = Self::one(region.precision());
        let derivative = match chart {
            Chart::Origin => region.add(&one).mul(&region.exp()?),
            _ => {
                if !Self::valid_log_sheet(chart, region) {
                    return Err(Error::NoCertificate);
                }
                one.add(&region.recip()?)
            }
        };
        let (a, b) = inverse.midpoint();
        let (x, y) = (derivative.real(), derivative.imaginary());
        let image = KrawczykBox::new(
            &[region.real().clone(), region.imaginary().clone()],
            &[residual.real().clone(), residual.imaginary().clone()],
            &[vec![x.clone(), y.neg()], vec![y.clone(), x.clone()]],
            &[vec![a.clone(), -b], vec![b.clone(), a.clone()]],
        )?
        .certify()?;
        let root = Self::new(image[0].clone(), image[1].clone());
        if matches!(chart, Chart::Origin) && !Self::principal_root(target, &root)? {
            return Err(Error::NoCertificate);
        }
        Ok(root)
    }

    fn valid_log_sheet(chart: Chart, w: &Self) -> bool {
        let y = w.imaginary();
        match chart {
            Chart::Principal => w.real().is_strictly_positive() || !y.contains_zero(),
            Chart::Reflected(k) => {
                // For x < -1, y + arg(-w) = y - atan(y/|x|) has the sign
                // of y. The shifted target forces the correct half-plane,
                // or y=0 on the real W_{-1} lip. This also excludes the cut.
                w.real().upper() < -BigRational::one()
                    || (k > 0 && y.is_strictly_positive())
                    || (k < 0 && y.is_strictly_negative())
            }
            Chart::Origin => false,
        }
    }

    fn lambert_precision(z: &Self, branch: i64) -> Result<BinaryPrecision> {
        let bits = z.precision().bits();
        let index_bits = branch.unsigned_abs().bit_width();
        // The local inverse near -1/e has square-root conditioning.
        let near_fold = (-1..=1).contains(&branch)
            && z.real().mul_int(4).lower() < -BigRational::one()
            && z.real().mul_int(2).upper() > -BigRational::one()
            && z.imaginary().mul_int(4).abs().lower() < BigRational::one();
        let extra = if near_fold { bits } else { 0 };
        let work = bits
            .checked_add(extra)
            .and_then(|b| b.checked_add(index_bits))
            .and_then(|b| b.checked_add(GUARD_BITS))
            .ok_or(Error::Limit("Lambert W working precision"))?;
        BinaryPrecision::new(work.min(MAX_BINARY_PRECISION_BITS))
            .map_err(|_| Error::Limit("Lambert W working precision"))
    }

    fn midpoint_ball(z: &Self) -> Self {
        let (x, y) = z.midpoint();
        Self::from_rationals(x, y, z.precision())
    }

    fn principal_root(z: &Self, w: &Self) -> Result<bool> {
        // In the open unit disk, |arg(w) + Im(w)| ≤ π by sin(t) ≤ π-t
        // on [0,π]. Real negative roots there are on the principal branch.
        if w.norm_squared().upper() < BigRational::one() {
            return Ok(true);
        }
        let y = w.imaginary();
        let pi = RealBall::pi(w.precision())?.lower();
        if w.real().is_strictly_positive() && y.abs().mul_int(2).upper() < pi {
            return Ok(true);
        }
        // Otherwise the lifted argument has magnitude < 2π. Its sine (the
        // sign of Im(z)) selects the correct half-turn, including +π only.
        Ok(y.abs().upper() < pi
            && ((y.is_strictly_positive() && !z.imaginary().lower().is_negative())
                || (y.is_strictly_negative() && z.imaginary().is_strictly_negative())))
    }
}

#[cfg(test)]
mod tests;
