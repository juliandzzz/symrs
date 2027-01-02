//! Table-free bit-burst kernels (Johansson, arXiv:2612.26963, §§4, 8).
//! Split short rational arguments exactly; only round when combining slices.

use num_bigint::BigInt;
use num_traits::{One, Signed, Zero};
use symrs_core::check_cancelled;

use super::{Dyadic, Result, Scale};
use crate::ball::dyadic::Fixed;

pub(super) fn exp(scale: &Scale, x: BigInt) -> Result<Fixed> {
    let mut factors = slices(scale, x).map(|(a, shift)| -> Result<_> {
        let terms = factorial_terms(scale.bits, shift.saturating_sub(a.bits()));
        let part = split(0, terms, &|k| {
            if k == 0 {
                Split::single(BigInt::one(), BigInt::one())
            } else {
                Split::single(a.clone(), BigInt::from(k) << shift)
            }
        })?;
        let [sum] = part.sums;
        Ok(scale.series(sum, &part.q))
    });
    let Some(first) = factors.next() else {
        return Ok(Fixed::exact(scale.one().lo));
    };
    factors.try_fold(first?, |y, factor| Ok(scale.product(&y, &factor?)))
}

pub(super) fn sin_cos(scale: &Scale, x: BigInt) -> Result<(Dyadic, Dyadic)> {
    let mut rotations = slices(scale, x).map(|(a, shift)| -> Result<_> {
        let terms = factorial_terms(scale.bits, shift.saturating_sub(a.bits())).div_ceil(2);
        let step = -(&a * &a);
        // sin(t)/t and cos(t) have common denominator (2k+1)! and differ
        // only by the weight 2k+1. Both sums share a single product tree.
        let part = split(0, terms, &|k| {
            let odd = 2 * k + 1;
            let (r, q) = if k == 0 {
                (BigInt::one(), BigInt::one())
            } else {
                (step.clone(), (BigInt::from(2 * k) * odd) << (2 * shift))
            };
            Split {
                sums: [r.clone(), &r * odd],
                r,
                q,
            }
        })?;
        let [sin, cos] = part.sums;
        let sin = scale.series(sin * a, &(&part.q << shift));
        Ok((sin, scale.series(cos, &part.q)))
    });
    let Some(first) = rotations.next() else {
        return Ok((Dyadic::point(BigInt::zero()), scale.one()));
    };
    let (mut sin, mut cos) = first?;
    for rotation in rotations {
        let (s, c) = rotation?;
        (sin, cos) = (
            scale.product(&sin, &c).add(scale.product(&cos, &s)),
            scale.product(&cos, &c).sub(scale.product(&sin, &s)),
        );
    }
    Ok((sin.bounds(), cos.bounds()))
}

/// Successively double the number of consumed fraction bits. Skipping leading
/// zero runs keeps the root products small even for very sparse arguments.
fn slices(scale: &Scale, x: BigInt) -> impl Iterator<Item = (BigInt, u64)> {
    debug_assert!(scale.within_unit(&x));
    let negative = x.is_negative();
    let mut remaining = x.abs();
    let bits = u64::from(scale.bits);
    let mut cut = u64::from(bits.ilog2());
    std::iter::from_fn(move || {
        if remaining.is_zero() {
            return None;
        }
        let leading = (bits + 1) - remaining.bits();
        cut = cut.max(2 * leading).min(bits);
        let mut a = &remaining >> (bits - cut);
        remaining -= &a << (bits - cut);
        let zeros = a
            .trailing_zeros()
            .expect("slice contains the leading bit")
            .min(cut);
        a >>= zeros;
        Some((if negative { -a } else { a }, cut - zeros))
    })
}

/// For |t| <= 2^-r <= 1, the tail starting at t^k/k! is at most twice
/// its first term. Bound log2(k!) below by summing floor(log2(j)).
fn factorial_terms(bits: u32, r: u64) -> u64 {
    let target = u128::from(bits) + 1;
    let (mut lo, mut hi) = (1, u64::from(bits) + 2);
    while lo < hi {
        let k = lo.midpoint(hi);
        let log = k.ilog2();
        let factorial = (k + 1) * u64::from(log) + 2 - (2_u64 << log);
        if u128::from(k) * u128::from(r) + u128::from(factorial) >= target {
            hi = k;
        } else {
            lo = k + 1;
        }
    }
    lo
}

#[derive(Clone, Copy)]
pub(super) enum Odd {
    Atan,
    Atanh,
}

impl Odd {
    /// Use the subtraction laws for atan and atanh to peel off short dyadic
    /// slices. For 0 <= t <= x <= 1/2, the residual (x-t)/(1 ± xt) stays
    /// in [0,x]. The decomposition is exact until the final truncation.
    pub(super) fn evaluate(self, scale: &Scale, mut n: BigInt, mut d: BigInt) -> Result<Dyadic> {
        debug_assert!(d.is_positive() && !n.is_negative() && (&n << 1_u32) <= d);
        let bits = u64::from(scale.bits);
        let mut cut = u64::from(bits.ilog2());
        let mut sum = Fixed::exact(BigInt::zero());
        while !n.is_zero() {
            check_cancelled()?;
            cut = cut.max(d.bits() - n.bits() + 1).min(bits);
            if d.bits() <= cut {
                sum = sum.add(self.slice(scale, &n, &d)?);
                break;
            }
            let a = (&n << cut) / &d;
            if !a.is_zero() {
                sum = sum.add(self.slice(scale, &a, &(BigInt::one() << cut))?);
            }
            if cut == bits {
                // The derivative of either inverse is at most 4/3 on [0,1/2].
                sum = sum.widen(2);
                break;
            }
            let numerator = (&n << cut) - &d * &a;
            d = match self {
                Self::Atan => (d << cut) + n * &a,
                Self::Atanh => (d << cut) - n * &a,
            };
            n = numerator;
            cut *= 2;
        }
        Ok(sum.bounds())
    }

    pub(super) fn reciprocal(self, scale: &Scale, denominator: u32) -> Result<Dyadic> {
        Ok(self
            .slice(scale, &BigInt::one(), &BigInt::from(denominator))?
            .bounds())
    }

    fn slice(self, scale: &Scale, n: &BigInt, d: &BigInt) -> Result<Fixed> {
        // The last residual often needs only its linear term. On [0,1/2],
        // the tail is at most x³ / (3(1-x²)) < x³.
        let leading = (d.bits() - n.bits()).saturating_sub(1);
        if leading >= u64::from(scale.bits).div_ceil(3) {
            return Ok(scale.series(n.clone(), d));
        }
        let a = n * n;
        let b = d * d;
        let diff = b.bits() - a.bits();
        let decay = diff - u64::from((&a << diff) > b);
        // Consecutive magnitudes decrease by at least 2^decay >= 4.
        let terms = (u64::from(scale.bits) + 1).div_ceil(decay);
        let step = match self {
            Self::Atan => -a,
            Self::Atanh => a,
        };
        let part = split(0, terms, &|k| {
            if k == 0 {
                Split::single(BigInt::one(), BigInt::one())
            } else {
                Split::single(&step * (2 * k - 1), &b * (2 * k + 1))
            }
        })?;
        let [sum] = part.sums;
        Ok(scale.series(sum * n, &(part.q * d)))
    }
}

/// Each node represents the normalized sums T/Q and the product R/Q of
/// successive term ratios. A leaf includes its ratio in each weighted term.
struct Split<const N: usize> {
    sums: [BigInt; N],
    r: BigInt,
    q: BigInt,
}

impl Split<1> {
    fn single(r: BigInt, q: BigInt) -> Self {
        Self {
            sums: [r.clone()],
            r,
            q,
        }
    }
}

fn split<const N: usize>(
    start: u64,
    end: u64,
    leaf: &impl Fn(u64) -> Split<N>,
) -> Result<Split<N>> {
    if end - start == 1 {
        return Ok(leaf(start));
    }
    check_cancelled()?;
    let mid = start.midpoint(end);
    let left = split(start, mid, leaf)?;
    let right = split(mid, end, leaf)?;
    Ok(Split {
        sums: std::array::from_fn(|i| &left.sums[i] * &right.q + &left.r * &right.sums[i]),
        r: left.r * right.r,
        q: left.q * right.q,
    })
}
