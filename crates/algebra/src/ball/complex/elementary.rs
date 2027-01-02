//! Elementary functions on rectangular complex enclosures.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed};

use super::{BinaryPrecision, ComplexBall, Error, RealBall, Result};

impl ComplexBall {
    /// Encloses π on the real axis.
    pub fn pi(precision: BinaryPrecision) -> Result<Self> {
        Ok(Self::from_real(RealBall::pi(precision)?))
    }

    /// Encloses Euler's number on the real axis.
    pub fn e(precision: BinaryPrecision) -> Result<Self> {
        Ok(Self::from_real(RealBall::e(precision)?))
    }

    /// Encloses the complex exponential.
    pub fn exp(&self) -> Result<Self> {
        let scale = self.real.exp()?;
        let (sin, cos) = self.imaginary.sin_cos()?;
        Ok(Self::new(scale.mul(&cos), scale.mul(&sin)))
    }

    /// Encloses the complex sine.
    pub fn sin(&self) -> Result<Self> {
        Ok(self.sin_cos()?.0)
    }

    /// Encloses the complex cosine.
    pub fn cos(&self) -> Result<Self> {
        Ok(self.sin_cos()?.1)
    }

    fn sin_cos(&self) -> Result<(Self, Self)> {
        let (sin, cos) = self.real.sin_cos()?;
        let (sinh, cosh) = self.imaginary.sinh_cosh()?;
        Ok((
            Self::new(sin.mul(&cosh), cos.mul(&sinh)),
            Self::new(cos.mul(&cosh), sin.mul(&sinh).neg()),
        ))
    }

    /// Encloses the tangent when the cosine enclosure excludes zero.
    pub fn tan(&self) -> Result<Self> {
        let (sin, cos) = self.sin_cos()?;
        sin.div(&cos)
    }

    /// Encloses the cotangent when the sine enclosure excludes zero.
    pub fn cot(&self) -> Result<Self> {
        let (sin, cos) = self.sin_cos()?;
        cos.div(&sin)
    }

    /// Encloses the secant when the cosine enclosure excludes zero.
    pub fn sec(&self) -> Result<Self> {
        self.cos()?.recip()
    }

    /// Encloses the cosecant when the sine enclosure excludes zero.
    pub fn csc(&self) -> Result<Self> {
        self.sin()?.recip()
    }

    /// Encloses the complex hyperbolic sine.
    pub fn sinh(&self) -> Result<Self> {
        Ok(self.sinh_cosh()?.0)
    }

    /// Encloses the complex hyperbolic cosine.
    pub fn cosh(&self) -> Result<Self> {
        Ok(self.sinh_cosh()?.1)
    }

    fn sinh_cosh(&self) -> Result<(Self, Self)> {
        let (sin, cos) = self.imaginary.sin_cos()?;
        let (sinh, cosh) = self.real.sinh_cosh()?;
        Ok((
            Self::new(sinh.mul(&cos), cosh.mul(&sin)),
            Self::new(cosh.mul(&cos), sinh.mul(&sin)),
        ))
    }

    /// Encloses the hyperbolic tangent when the hyperbolic cosine enclosure excludes zero.
    pub fn tanh(&self) -> Result<Self> {
        let (sinh, cosh) = self.sinh_cosh()?;
        sinh.div(&cosh)
    }

    /// Encloses the hyperbolic cotangent when the hyperbolic sine enclosure excludes zero.
    pub fn coth(&self) -> Result<Self> {
        let (sinh, cosh) = self.sinh_cosh()?;
        cosh.div(&sinh)
    }

    /// Encloses the hyperbolic secant when the hyperbolic cosine enclosure excludes zero.
    pub fn sech(&self) -> Result<Self> {
        self.cosh()?.recip()
    }

    /// Encloses the hyperbolic cosecant when the hyperbolic sine enclosure excludes zero.
    pub fn csch(&self) -> Result<Self> {
        self.sinh()?.recip()
    }

    /// Encloses the principal logarithm with argument in `(-π, π]`.
    ///
    /// Rejects rectangles containing zero. On the negative real axis the
    /// argument is +π; a rectangle meeting the cut from below yields an
    /// enclosure of both the on-cut and lower-side values.
    pub fn ln(&self) -> Result<Self> {
        if self.contains_zero() {
            return Err(Error::Domain("complex logarithm requires excluding zero"));
        }
        let norm_log = self.norm_squared().ln()?;
        let real = half_interval(norm_log.lower(), norm_log.upper(), self.precision());
        Ok(Self {
            real,
            imaginary: self.principal_argument()?,
        })
    }

    /// Encloses the principal arctangent using `[Log(1+i z) − Log(1−i z)]/(2i)`.
    ///
    /// This formula uses the +π boundary value of [`Self::ln`]. Its cuts lie
    /// on the imaginary axis above +i and below −i. A rectangle containing
    /// either endpoint (a singularity) is rejected.
    pub fn atan(&self) -> Result<Self> {
        if self.is_real() {
            return Ok(Self::from_real(self.real.atan()?));
        }
        let precision = self.precision();
        let one = BigRational::one();
        let (lo, hi) = (self.imaginary.lower(), self.imaginary.upper());
        let plus = Self {
            real: RealBall::ordered_bounds(&one - &hi, &one - &lo, precision),
            imaginary: self.real.clone(),
        };
        let minus = Self {
            real: RealBall::ordered_bounds(&one + lo, one + hi, precision),
            imaginary: self.real.neg(),
        };
        if plus.contains_zero() || minus.contains_zero() {
            return Err(Error::Domain("complex arctangent requires excluding ±i"));
        }
        let plus = plus.ln()?;
        let minus = minus.ln()?;
        Ok(Self {
            real: half_interval(
                plus.imaginary.lower() - minus.imaginary.upper(),
                plus.imaginary.upper() - minus.imaginary.lower(),
                precision,
            ),
            imaginary: half_interval(
                minus.real.lower() - plus.real.upper(),
                minus.real.upper() - plus.real.lower(),
                precision,
            ),
        })
    }

    fn principal_argument(&self) -> Result<RealBall> {
        if self.real.is_strictly_positive() {
            return self.imaginary.div(&self.real)?.atan();
        }
        let precision = self.precision();
        let pi = RealBall::pi(precision)?;
        if self.real.is_strictly_negative() {
            if self.imaginary.lower().is_negative() && self.imaginary.contains_zero() {
                let bound = pi.upper();
                return Ok(RealBall::ordered_bounds(-&bound, bound, precision));
            }
            let correction = if self.imaginary.is_strictly_negative() {
                pi.neg()
            } else {
                pi
            };
            Ok(self.imaginary.div(&self.real)?.atan()?.add(&correction))
        } else {
            // Since the rectangle excludes the origin, the imaginary projection excludes zero.
            let pi_half = half_interval(pi.lower(), pi.upper(), precision);
            let correction = if self.imaginary.is_strictly_negative() {
                pi_half.neg()
            } else {
                pi_half
            };
            Ok(correction.sub(&self.real.div(&self.imaginary)?.atan()?))
        }
    }
}

fn half_interval(lo: BigRational, hi: BigRational, precision: BinaryPrecision) -> RealBall {
    let two = BigInt::from(2);
    RealBall::outround(lo / &two, hi / two, precision)
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_traits::Zero;

    fn integer(value: i32) -> BigRational {
        BigRational::from_integer(value.into())
    }

    fn precision(bits: u32) -> BinaryPrecision {
        BinaryPrecision::new(bits).unwrap()
    }

    fn rect(re: (i32, i32), im: (i32, i32), p: BinaryPrecision) -> ComplexBall {
        ComplexBall::new(
            RealBall::from_bounds(integer(re.0), integer(re.1), p).unwrap(),
            RealBall::from_bounds(integer(im.0), integer(im.1), p).unwrap(),
        )
    }

    #[test]
    fn principal_compositions_preserve_dense_complex_inputs() {
        for bits in [256, 1024, 2048] {
            let p = precision(bits);
            let z = ComplexBall::from_rationals(
                &BigRational::new(5.into(), 7.into()),
                &BigRational::new((-4).into(), 11.into()),
                p,
            );
            let one = ComplexBall::one(p);
            let bound = BigRational::new(256.into(), BigInt::one() << bits);
            let angle = z.atan().unwrap();
            let tan = angle.tan().unwrap();
            for result in [
                z.exp().unwrap().ln().unwrap(),
                z.ln().unwrap().exp().unwrap(),
                z.sqrt().square(),
                tan,
            ] {
                assert!(result.encloses(&z));
                assert!(result.diameter().upper() <= bound);
            }
            let identity = z.sin().unwrap().square().add(&z.cos().unwrap().square());
            assert!(identity.encloses(&one));
            assert!(identity.diameter().upper() <= bound);
        }
    }

    #[test]
    fn entire_functions_have_correct_imaginary_axis_signs() {
        let p = precision(16);
        let z = rect((0, 0), (1, 1), p);
        assert!(z.exp().unwrap().real().is_strictly_positive());
        assert!(z.exp().unwrap().imaginary().is_strictly_positive());
        assert!(z.sin().unwrap().real().upper().is_zero());
        assert!(z.sin().unwrap().imaginary().is_strictly_positive());
        assert!(z.cos().unwrap().is_real());
        assert!(z.cos().unwrap().real().lower() > integer(1));
        assert!(z.sinh().unwrap().real().upper().is_zero());
        assert!(z.sinh().unwrap().imaginary().is_strictly_positive());
        assert!(z.cosh().unwrap().is_real());
        assert!(z.cosh().unwrap().real().upper() < integer(1));
        let first_quadrant = rect((1, 1), (1, 1), p);
        assert!(
            first_quadrant
                .cos()
                .unwrap()
                .imaginary()
                .is_strictly_negative()
        );
        assert!(
            first_quadrant
                .cosh()
                .unwrap()
                .imaginary()
                .is_strictly_positive()
        );
    }

    #[test]
    fn logarithm_tracks_cut_and_excludes_only_origin() {
        let p = precision(20);
        let pi = ComplexBall::pi(p).unwrap();
        assert!(pi.is_real());
        assert!(pi.real().lower() > integer(3) && pi.real().upper() < integer(4));
        assert!(
            ComplexBall::e(p)
                .unwrap()
                .ln()
                .unwrap()
                .contains(&integer(1), &integer(0))
        );
        assert!(matches!(
            rect((-1, 1), (-1, 1), p).ln(),
            Err(Error::Domain(_))
        ));
        let tiny = BigRational::new(1.into(), (1_i64 << 40).into());
        let tiny = ComplexBall::from_rationals(&tiny, &integer(0), p)
            .ln()
            .unwrap();
        assert!(tiny.is_real());
        assert!(tiny.real().is_strictly_negative());

        let cut = rect((-2, -2), (0, 0), p).ln().unwrap();
        assert!(cut.imaginary().encloses(pi.real()));
        let touches = rect((-2, -1), (-1, 0), p).ln().unwrap();
        assert!(touches.imaginary().encloses(pi.real()));
        assert!(touches.imaginary().encloses(&pi.real().neg()));
        let above = rect((-2, -1), (0, 1), p).ln().unwrap();
        assert!(above.imaginary().is_strictly_positive());
        let below = rect((-2, -1), (-2, -1), p).ln().unwrap();
        assert!(below.imaginary().is_strictly_negative());
        let excludes_zero = rect((-2, 1), (1, 2), p).ln().unwrap();
        assert!(excludes_zero.imaginary().is_strictly_positive());
    }

    #[test]
    fn arctangent_handles_cut_values_and_rejects_both_singularities() {
        let p = precision(16);
        for singularity in [-1, 1] {
            assert!(matches!(
                rect((-1, 0), (singularity, singularity), p).atan(),
                Err(Error::Domain(_))
            ));
        }
        let pi = RealBall::pi(p).unwrap();
        let quarter_pi = pi.div(&RealBall::from_rational(&integer(4), p)).unwrap();

        let pi_half = half_interval(pi.lower(), pi.upper(), p);
        let real = rect((1, 1), (0, 0), p).atan().unwrap();
        assert!(real.is_real());
        assert!(real.real().overlaps(&quarter_pi));
        let on_upper_cut = rect((0, 0), (2, 2), p).atan().unwrap();
        assert!(on_upper_cut.real().encloses(&pi_half));
        assert!(on_upper_cut.imaginary().is_strictly_positive());
        let on_lower_cut = rect((0, 0), (-2, -2), p).atan().unwrap();
        assert!(on_lower_cut.real().encloses(&pi_half.neg()));
        assert!(on_lower_cut.imaginary().is_strictly_negative());
        let crossing = rect((-1, 1), (2, 3), p).atan().unwrap();
        assert!(crossing.real().encloses(&pi_half));
        assert!(crossing.real().encloses(&pi_half.neg()));
        let just_off_pole = BigRational::one() - BigRational::new(1.into(), (1_i64 << 40).into());
        let atan = ComplexBall::from_rationals(&integer(0), &just_off_pole, p)
            .atan()
            .unwrap();
        assert!(atan.real().upper().is_zero());
        assert!(atan.imaginary().is_strictly_positive());
    }
}
