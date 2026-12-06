//! Outward-rounded, fixed-binary-point intervals for certified elliptic computations.

use std::cmp::Ordering;

use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::high_precision::{BinaryPrecision, HighPrecisionReal};

use crate::{AntError, Result};

#[derive(Clone, Debug)]
pub(super) struct Ball {
    lo: BigInt,
    hi: BigInt,
    precision: BinaryPrecision,
}

impl Ball {
    pub(super) fn integer(n: impl Into<BigInt>, precision: BinaryPrecision) -> Self {
        let value = n.into() << precision.bits();
        Self {
            lo: value.clone(),
            hi: value,
            precision,
        }
    }

    pub(super) fn rational(x: &BigRational, precision: BinaryPrecision) -> Self {
        let n = x.numer() << precision.bits();
        Self {
            lo: n.div_floor(x.denom()),
            hi: n.div_ceil(x.denom()),
            precision,
        }
    }

    pub(super) fn precision(&self) -> BinaryPrecision {
        self.precision
    }

    pub(super) fn endpoints(&self) -> (BigRational, BigRational) {
        let scale = self.scale();
        (
            BigRational::new(self.lo.clone(), scale.clone()),
            BigRational::new(self.hi.clone(), scale),
        )
    }

    pub(super) fn midpoint(&self, precision: BinaryPrecision) -> Result<HighPrecisionReal> {
        let midpoint = BigRational::new(&self.lo + &self.hi, self.scale() << 1_u32);
        Ok(HighPrecisionReal::from_rational(&midpoint, precision)?)
    }

    pub(super) fn sign(&self) -> Option<Ordering> {
        if self.lo.is_positive() {
            Some(Ordering::Greater)
        } else if self.hi.is_negative() {
            Some(Ordering::Less)
        } else if self.hi.is_zero() && self.lo.is_zero() {
            Some(Ordering::Equal)
        } else {
            None
        }
    }

    pub(super) fn contains_zero(&self) -> bool {
        !self.lo.is_positive() && !self.hi.is_negative()
    }

    pub(super) fn below(&self, other: &Self) -> bool {
        self.hi < other.lo
    }

    pub(super) fn add(&self, rhs: &Self) -> Self {
        Self {
            lo: &self.lo + &rhs.lo,
            hi: &self.hi + &rhs.hi,
            precision: self.precision,
        }
    }

    pub(super) fn neg(&self) -> Self {
        Self {
            lo: -&self.hi,
            hi: -&self.lo,
            precision: self.precision,
        }
    }

    pub(super) fn sub(&self, rhs: &Self) -> Self {
        self.add(&rhs.neg())
    }

    pub(super) fn abs(&self) -> Self {
        if !self.lo.is_negative() {
            self.clone()
        } else if !self.hi.is_positive() {
            self.neg()
        } else {
            Self {
                lo: BigInt::zero(),
                hi: (-&self.lo).max(self.hi.clone()),
                precision: self.precision,
            }
        }
    }

    pub(super) fn max(&self, rhs: &Self) -> Self {
        Self {
            lo: self.lo.clone().max(rhs.lo.clone()),
            hi: self.hi.clone().max(rhs.hi.clone()),
            precision: self.precision,
        }
    }

    pub(super) fn hull(&self, rhs: &Self) -> Self {
        Self {
            lo: self.lo.clone().min(rhs.lo.clone()),
            hi: self.hi.clone().max(rhs.hi.clone()),
            precision: self.precision,
        }
    }

    pub(super) fn mul(&self, rhs: &Self) -> Self {
        let products = [
            &self.lo * &rhs.lo,
            &self.lo * &rhs.hi,
            &self.hi * &rhs.lo,
            &self.hi * &rhs.hi,
        ];
        let scale = self.scale();
        Self {
            lo: products
                .iter()
                .min()
                .expect("four endpoints")
                .div_floor(&scale),
            hi: products
                .iter()
                .max()
                .expect("four endpoints")
                .div_ceil(&scale),
            precision: self.precision,
        }
    }

    pub(super) fn div(&self, rhs: &Self) -> Result<Self> {
        if rhs.contains_zero() {
            return Err(AntError::Arithmetic("interval divisor contains zero"));
        }
        let scale = self.scale().pow(2);
        Ok(self.mul(&Self {
            lo: scale.div_floor(&rhs.hi),
            hi: scale.div_ceil(&rhs.lo),
            precision: self.precision,
        }))
    }

    pub(super) fn mul_int(&self, rhs: impl Into<BigInt>) -> Self {
        let n = rhs.into();
        let a = &self.lo * &n;
        let b = &self.hi * &n;
        let (lo, hi) = if n.is_negative() { (b, a) } else { (a, b) };
        Self {
            lo,
            hi,
            precision: self.precision,
        }
    }

    pub(super) fn div_int(&self, rhs: impl Into<BigInt>) -> Self {
        let n = rhs.into();
        assert!(n.is_positive());
        Self {
            lo: self.lo.div_floor(&n),
            hi: self.hi.div_ceil(&n),
            precision: self.precision,
        }
    }

    pub(super) fn pow(&self, mut exponent: usize) -> Self {
        let mut out = Self::integer(1, self.precision);
        let mut base = self.clone();
        while exponent > 0 {
            if exponent % 2 == 1 {
                out = out.mul(&base);
            }
            exponent /= 2;
            if exponent > 0 {
                base = base.mul(&base);
            }
        }
        out
    }

    pub(super) fn sqrt(&self) -> Result<Self> {
        if self.lo.is_negative() {
            return Err(AntError::Arithmetic("negative interval square root"));
        }
        let power = self.scale();
        let lo = (&self.lo * &power).sqrt();
        let upper = &self.hi * power;
        let mut hi = upper.sqrt();
        if &hi * &hi != upper {
            hi += 1;
        }
        Ok(Self {
            lo,
            hi,
            precision: self.precision,
        })
    }

    pub(super) fn exp_negative(&self) -> Self {
        debug_assert!(!self.hi.is_positive());
        let lo = self.exp_endpoint(&self.lo).lo;
        let hi = self.exp_endpoint(&self.hi).hi;
        Self {
            lo,
            hi,
            precision: self.precision,
        }
    }

    pub(super) fn exp(&self) -> Result<Self> {
        let endpoint = |x: &BigInt| {
            if x.is_positive() {
                Self::integer(1, self.precision).div(&self.exp_endpoint(&(-x)))
            } else {
                Ok(self.exp_endpoint(x))
            }
        };
        Ok(Self {
            lo: endpoint(&self.lo)?.lo,
            hi: endpoint(&self.hi)?.hi,
            precision: self.precision,
        })
    }

    pub(super) fn ln(&self) -> Result<Self> {
        if !self.lo.is_positive() {
            return Err(AntError::Arithmetic("nonpositive interval logarithm"));
        }
        let ln_two = self.log_mantissa(&Self::integer(2, self.precision))?;
        let endpoint = |x: &BigInt| {
            let exponent = x.bits() as i64 - 1 - i64::from(self.precision.bits());
            let z = Self {
                lo: x.clone(),
                hi: x.clone(),
                precision: self.precision,
            };
            let m = if exponent > 0 {
                z.div_int(BigInt::one() << exponent as usize)
            } else {
                z.mul_int(BigInt::one() << exponent.unsigned_abs() as usize)
            };
            self.log_mantissa(&m)
                .map(|log| log.add(&ln_two.mul_int(exponent)))
        };
        Ok(Self {
            lo: endpoint(&self.lo)?.lo,
            hi: endpoint(&self.hi)?.hi,
            precision: self.precision,
        })
    }

    pub(super) fn pi(precision: BinaryPrecision) -> Self {
        let atan = |denom: u32| {
            let x = Self::integer(1, precision).div_int(denom);
            let ratio = x.mul(&x).neg();
            let mut term = x;
            let mut sum = Self::integer(0, precision);
            for j in 0.. {
                if term.within_one_ulp() {
                    return sum.widen(&term);
                }
                sum = sum.add(&term.div_int(2 * j + 1));
                term = term.mul(&ratio);
            }
            unreachable!()
        };
        atan(5).mul_int(16).sub(&atan(239).mul_int(4))
    }

    pub(super) fn widen(&self, radius: &Self) -> Self {
        let r = radius.abs().hi;
        Self {
            lo: &self.lo - &r,
            hi: &self.hi + r,
            precision: self.precision,
        }
    }

    fn scale(&self) -> BigInt {
        BigInt::one() << self.precision.bits()
    }

    fn within_one_ulp(&self) -> bool {
        self.lo >= -BigInt::one() && self.hi <= BigInt::one()
    }

    fn exp_endpoint(&self, x: &BigInt) -> Self {
        assert!(!x.is_positive());
        if -x >= self.scale() * self.precision.bits() {
            return Self {
                lo: BigInt::zero(),
                hi: BigInt::one(),
                precision: self.precision,
            };
        }
        let shifts = (x.bits() + 1).saturating_sub(u64::from(self.precision.bits()));
        let arg = Self {
            lo: x.clone(),
            hi: x.clone(),
            precision: self.precision,
        }
        .div_int(BigInt::one() << shifts);
        let mut sum = Self::integer(1, self.precision);
        let mut term = sum.clone();
        for j in 1.. {
            term = term.mul(&arg).div_int(j);
            if term.within_one_ulp() {
                break;
            }
            sum = sum.add(&term);
        }
        sum = sum.widen(&term);
        for _ in 0..shifts {
            sum = sum.mul(&sum);
        }
        sum
    }

    fn log_mantissa(&self, m: &Self) -> Result<Self> {
        let one = Self::integer(1, self.precision);
        let z = m.sub(&one).div(&m.add(&one))?;
        let ratio = z.mul(&z);
        let mut power = z;
        let mut sum = Self::integer(0, self.precision);
        for j in 0.. {
            if power.within_one_ulp() {
                return Ok(sum.mul_int(2).widen(&power.mul_int(4)));
            }
            sum = sum.add(&power.div_int(2 * j + 1));
            power = power.mul(&ratio);
        }
        unreachable!()
    }
}
