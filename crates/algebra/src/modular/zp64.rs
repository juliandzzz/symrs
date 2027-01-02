use num_bigint::{BigInt, Sign};
use num_rational::BigRational;

use super::number_theory::is_prime_u64;

/// A prime field with full-width `u64` residues.
///
/// Arithmetic takes canonical residues in `[0, p)`; use [`Self::normalize`]
/// to reduce an arbitrary `u64`. All arithmetic results are canonical.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Zp64 {
    prime: u64,
    reciprocal_hi: u64,
    reciprocal_lo: u64,
}

/// An ordered pool of distinct prime fields for a bounded modular computation.
/// Construct once and reuse across independent calls or reconstruction retries.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PrimePool(Box<[Zp64]>);

impl PrimePool {
    /// Validates primality and rejects repeated characteristics, which cannot
    /// contribute independent CRT congruences. An empty pool is valid.
    pub fn new(primes: &[u64]) -> Option<Self> {
        let mut seen = std::collections::BTreeSet::new();
        let fields = primes
            .iter()
            .map(|&prime| {
                seen.insert(prime).then_some(())?;
                Zp64::new(prime)
            })
            .collect::<Option<_>>()?;
        Some(Self(fields))
    }

    /// Iterates over the fields in the supplied order.
    pub fn fields(&self) -> impl Iterator<Item = Zp64> + Clone + '_ {
        self.0.iter().copied()
    }
}

impl Zp64 {
    /// Constructs the field if `prime` is prime, without restricting its width.
    pub fn new(prime: u64) -> Option<Self> {
        if !is_prime_u64(prime) {
            return None;
        }
        let reciprocal = u128::MAX / u128::from(prime);
        Some(Self {
            prime,
            reciprocal_hi: (reciprocal >> 64) as u64,
            reciprocal_lo: reciprocal as u64,
        })
    }

    /// Returns the field characteristic.
    pub const fn characteristic(self) -> u64 {
        self.prime
    }

    /// Reduces an arbitrary unsigned integer to the canonical residue range.
    pub const fn normalize(self, value: u64) -> u64 {
        let q = ((value as u128 * self.reciprocal_hi as u128) >> 64) as u64;
        subtract_once(value - q * self.prime, self.prime)
    }

    /// Canonical residue of an arbitrary signed integer, without allocating a remainder.
    pub fn reduce_bigint(self, value: &BigInt) -> u64 {
        let residue = value.iter_u64_digits().rev().fold(0_u64, |r, limb| {
            self.reduce_wide((u128::from(r) << 64) | u128::from(limb))
        });
        match value.sign() {
            Sign::Minus => self.neg(residue),
            _ => residue,
        }
    }

    /// Reduces a rational number, returning `None` if the denominator vanishes.
    pub fn reduce_rational(self, value: &BigRational) -> Option<u64> {
        let n = self.reduce_bigint(value.numer());
        let d = self.reduce_bigint(value.denom());
        if d == 1 { Some(n) } else { self.div(n, d) }
    }

    #[inline]
    pub fn add(self, lhs: u64, rhs: u64) -> u64 {
        debug_assert!(lhs < self.prime && rhs < self.prime);
        add_mod(lhs, rhs, self.prime)
    }

    #[inline]
    pub fn sub(self, lhs: u64, rhs: u64) -> u64 {
        debug_assert!(lhs < self.prime && rhs < self.prime);
        sub_mod(lhs, rhs, self.prime)
    }

    pub fn neg(self, value: u64) -> u64 {
        self.sub(0, value)
    }

    #[inline]
    pub fn mul(self, lhs: u64, rhs: u64) -> u64 {
        debug_assert!(lhs < self.prime && rhs < self.prime);
        if self.prime <= u64::from(u32::MAX) {
            return self.normalize(lhs * rhs);
        }
        self.reduce_wide(u128::from(lhs) * u128::from(rhs))
    }

    /// Barrett reduction for a deferred dot product or convolution coefficient.
    #[inline]
    fn reduce_wide(self, value: u128) -> u64 {
        // For B = 2^64 and m = floor((B²-1)/p), q = floor(value*m/B²)
        // underestimates value/p by at most one integer. Compute the top
        // two words of the product, including both middle-word carries.
        let (lo, hi) = (value as u64, (value >> 64) as u64);
        let cross = u128::from(hi) * u128::from(self.reciprocal_lo)
            + u128::from(high_product(lo, self.reciprocal_lo));
        let middle = u128::from(lo) * u128::from(self.reciprocal_hi) + u128::from(cross as u64);
        let q = u128::from(hi) * u128::from(self.reciprocal_hi) + (cross >> 64) + (middle >> 64);
        if self.prime < 1 << 63 {
            // The unreduced remainder lies in [0, 2p), hence fits one limb.
            let r = lo.wrapping_sub((q as u64).wrapping_mul(self.prime));
            return subtract_once(r, self.prime);
        }
        let p = u128::from(self.prime);
        let r = value - q * p;
        correct_wide(r, p)
    }

    /// Adds `src` into `dst` modulo the characteristic. Lengths must match.
    #[inline]
    pub fn vec_add_mod(self, dst: &mut [u64], src: &[u64]) {
        self.update(dst, src, Update::Add);
    }

    /// Subtracts `src` from `dst` modulo the characteristic. Lengths must match.
    #[inline]
    pub fn vec_sub_mod(self, dst: &mut [u64], src: &[u64]) {
        self.update(dst, src, Update::Sub);
    }

    /// Multiplies every residue in `dst` by the canonical scalar `c`.
    #[inline]
    pub fn vec_mul_scalar_mod(self, dst: &mut [u64], c: u64) {
        self.update(dst, &[], Update::Scale(self.multiplier(c)));
    }

    /// Computes `dst[i] += c * src[i]` in the field. Lengths must match.
    #[inline]
    pub fn vec_fma_mod(self, dst: &mut [u64], src: &[u64], c: u64) {
        self.update(dst, src, Update::Fma(self.multiplier(c)));
    }

    /// Whether a canonical word plus `terms` unreduced products fits in u64.
    pub(crate) fn products_fit_word(self, terms: usize) -> bool {
        terms as u64 <= word_capacity(self.prime)
    }

    /// Widening MAC without reduction. The caller must bound the total
    /// number of updates since normalization with `products_fit_word`.
    #[inline]
    pub(crate) fn vec_accumulate_word(self, dst: &mut [u64], src: &[u64], c: u64) {
        debug_assert!(self.prime <= u64::from(u32::MAX) && c < self.prime);
        self.update(dst, src, Update::Accumulate(c));
    }

    /// Computes the dot product of two equal-length canonical residue slices.
    #[inline]
    pub fn dot_product_mod(self, lhs: &[u64], rhs: &[u64]) -> u64 {
        assert_eq!(lhs.len(), rhs.len());
        if self.prime <= u64::from(u32::MAX) {
            #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
            if self.prime < 1 << 31 && simd::available(lhs.len(), self.prime) {
                // SAFETY: available detected the required ISA.
                let sum = unsafe { simd::dot(lhs, rhs, self.prime) };
                return self.reduce_wide(sum);
            }
            let sum = lhs.iter().zip(rhs).map(|(&x, &y)| u128::from(x * y)).sum();
            return self.reduce_wide(sum);
        }
        self.dot_wide(lhs, rhs)
    }

    #[inline]
    fn dot_wide(self, lhs: &[u64], rhs: &[u64]) -> u64 {
        // A slice has fewer than 2^64 terms. Keeping the carry word avoids
        // division even for primes so wide that two products overflow u128.
        let (mut sum, mut carries) = (0_u128, 0_u64);
        for (&x, &y) in lhs.iter().zip(rhs) {
            let (next, carry) = sum.overflowing_add(u128::from(x) * u128::from(y));
            sum = next;
            carries += u64::from(carry);
        }
        let low = self.reduce_wide(sum);
        if carries == 0 {
            return low;
        }
        // 2^128 mod p = -m*p mod 2^64 for odd p.
        let radix = self.reciprocal_lo.wrapping_mul(self.prime).wrapping_neg();
        self.reduce_wide(u128::from(carries) * u128::from(radix) + u128::from(low))
    }

    /// In-place NTT layer `(a, b) -> (a + w*b, a - w*b)` on equal-length halves.
    pub fn ntt_butterfly(self, left: &mut [u64], right: &mut [u64], w: u64) {
        self.butterfly::<false>(left, right, w);
    }

    /// Transposed NTT layer `(a, b) -> (a + b, w*(a - b))` on equal-length halves.
    pub fn ntt_butterfly_transpose(self, left: &mut [u64], right: &mut [u64], w: u64) {
        self.butterfly::<true>(left, right, w);
    }

    #[inline]
    fn butterfly<const TRANSPOSE: bool>(self, left: &mut [u64], right: &mut [u64], w: u64) {
        let factor = self.multiplier(w);
        let bound = self.prime;
        assert_eq!(left.len(), right.len());
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        let start = if simd::available(left.len(), bound) {
            // SAFETY: available detected the backend ISA; arrays enforce lane bounds.
            unsafe { simd::butterfly::<TRANSPOSE>(left, right, bound, factor) }
        } else {
            0
        };
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        let start = 0;
        for (a, b) in left[start..].iter_mut().zip(&mut right[start..]) {
            let t = if TRANSPOSE {
                *b
            } else {
                factor.apply(*b, bound)
            };
            let diff = sub_mod(*a, t, bound);
            *a = add_mod(*a, t, bound);
            *b = if TRANSPOSE {
                factor.apply(diff, bound)
            } else {
                diff
            };
        }
    }

    #[inline]
    fn update(self, dst: &mut [u64], src: &[u64], op: Update) {
        if !matches!(op, Update::Scale(_)) {
            assert_eq!(dst.len(), src.len());
        }
        #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
        let start = if simd::available(dst.len(), self.prime) {
            // SAFETY: available detected the required ISA.
            unsafe { simd::update(dst, src, op, self.prime) }
        } else {
            0
        };
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        let start = 0;
        for (i, d) in dst.iter_mut().enumerate().skip(start) {
            *d = match op {
                Update::Add => self.add(*d, src[i]),
                Update::Sub => self.sub(*d, src[i]),
                Update::Scale(c) => c.apply(*d, self.prime),
                Update::Accumulate(c) => *d + src[i] * c,
                Update::Fma(c) => self.add(*d, c.apply(src[i], self.prime)),
            };
        }
    }

    #[inline]
    fn multiplier(self, c: u64) -> Multiplier {
        debug_assert!(c < self.prime);
        // Shoup: floor(c*B/p) reused for every lane. For B = 2^64
        // the cached Barrett reciprocal gives the quotient up to one unit.
        let quotient = if self.prime <= u64::from(u32::MAX) {
            (c << 32) / self.prime
        } else if self.prime < 1 << 63 {
            let q = c
                .wrapping_mul(self.reciprocal_hi)
                .wrapping_add(high_product(c, self.reciprocal_lo));
            q + u64::from(q.wrapping_mul(self.prime).wrapping_neg() >= self.prime)
        } else {
            ((u128::from(c) << 64) / u128::from(self.prime)) as u64
        };
        Multiplier { c, quotient }
    }

    /// Computes `base` to the given power, with `0^0 = 1`.
    pub fn pow(self, mut base: u64, mut exponent: u64) -> u64 {
        debug_assert!(base < self.prime);
        let mut result = 1;
        while exponent != 0 {
            if exponent & 1 != 0 {
                result = self.mul(result, base);
            }
            exponent >>= 1;
            if exponent != 0 {
                base = self.mul(base, base);
            }
        }
        result
    }

    /// Returns the multiplicative inverse, or `None` for zero.
    pub fn inv(self, value: u64) -> Option<u64> {
        debug_assert!(value < self.prime);
        if value == 0 {
            return None;
        }
        let (mut remainder, mut next_remainder) = (self.prime, value);
        let (mut coefficient, mut next_coefficient) = (0_i128, 1_i128);
        while next_remainder != 0 {
            let quotient = remainder / next_remainder;
            (remainder, next_remainder) = (next_remainder, remainder % next_remainder);
            // The Bezout coefficients alternate in sign and grow to magnitude p,
            // so neither the product nor the difference can exceed p in magnitude.
            (coefficient, next_coefficient) = (
                next_coefficient,
                coefficient - i128::from(quotient) * next_coefficient,
            );
        }
        debug_assert_eq!(remainder, 1);
        Some(coefficient.rem_euclid(i128::from(self.prime)) as u64)
    }

    /// Divides by a nonzero residue; returns `None` for a zero denominator.
    pub fn div(self, numerator: u64, denominator: u64) -> Option<u64> {
        Some(self.mul(numerator, self.inv(denominator)?))
    }

    /// Inverts a slice in place using one inversion and linear-time products.
    /// Returns `None` and leaves the input unchanged if it contains zero.
    pub fn batch_inv(self, values: &mut [u64]) -> Option<()> {
        let mut prefixes = Vec::with_capacity(values.len());
        let mut product = 1;
        for &value in values.iter() {
            prefixes.push(product);
            product = self.mul(product, value);
        }
        let mut inverse = self.inv(product)?;
        for (value, prefix) in values.iter_mut().zip(prefixes).rev() {
            let input = *value;
            *value = self.mul(inverse, prefix);
            inverse = self.mul(inverse, input);
        }
        Some(())
    }
}

/// Yields up to `count` distinct primes strictly between `2^62` and `2^63`,
/// in deterministic descending order.
pub fn large_primes(count: usize) -> impl Iterator<Item = u64> {
    large_prime_fields(count).map(Zp64::characteristic)
}

pub(crate) fn large_prime_fields(count: usize) -> impl Iterator<Item = Zp64> + Clone {
    (((1_u64 << 62) + 1)..(1_u64 << 63))
        .rev()
        .step_by(2)
        .filter_map(Zp64::new)
        .take(count)
}

#[derive(Clone, Copy)]
enum Update {
    Add,
    Sub,
    Scale(Multiplier),
    Fma(Multiplier),
    Accumulate(u64),
}

#[derive(Clone, Copy)]
struct Multiplier {
    c: u64,
    quotient: u64,
}

impl Multiplier {
    #[inline]
    fn apply(self, x: u64, p: u64) -> u64 {
        let r = if p <= u64::from(u32::MAX) {
            x * self.c - ((x * self.quotient) >> 32) * p
        } else if p < 1 << 63 {
            self.lazy(x, p)
        } else {
            let q = high_product(x, self.quotient);
            let r = u128::from(x) * u128::from(self.c) - u128::from(q) * u128::from(p);
            return correct_wide(r, u128::from(p));
        };
        subtract_once(r, p)
    }

    #[inline]
    fn lazy(self, x: u64, p: u64) -> u64 {
        x.wrapping_mul(self.c)
            .wrapping_sub(high_product(x, self.quotient).wrapping_mul(p))
    }
}

fn word_capacity(p: u64) -> u64 {
    if p > u64::from(u32::MAX) {
        return 0;
    }
    let max = p - 1;
    (u64::MAX - max) / (max * max)
}

#[inline]
fn correct_wide(r: u128, p: u128) -> u64 {
    if r >= p { (r - p) as u64 } else { r as u64 }
}

#[inline]
fn high_product(x: u64, y: u64) -> u64 {
    ((u128::from(x) * u128::from(y)) >> 64) as u64
}

#[inline]
fn add_mod(lhs: u64, rhs: u64, p: u64) -> u64 {
    let cutoff = p - rhs;
    if lhs >= cutoff {
        lhs - cutoff
    } else {
        lhs + rhs
    }
}

#[inline]
fn sub_mod(lhs: u64, rhs: u64, p: u64) -> u64 {
    if lhs >= rhs {
        lhs - rhs
    } else {
        p - (rhs - lhs)
    }
}

#[inline]
const fn subtract_once(value: u64, p: u64) -> u64 {
    if value >= p { value - p } else { value }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
mod simd {
    use super::{Multiplier, Update};
    use backend::*;

    #[inline]
    pub(super) fn available(len: usize, p: u64) -> bool {
        // With p below 2^63 each correction is a signed test in [-p, p).
        if len < N * 2 || p >= 1 << 63 {
            return false;
        }
        #[cfg(target_arch = "aarch64")]
        {
            std::arch::is_aarch64_feature_detected!("neon")
        }
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx2")
        }
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
    pub(super) fn update(dst: &mut [u64], src: &[u64], op: Update, prime: u64) -> usize {
        let p = splat(prime);
        let (dst, _) = dst.as_chunks_mut::<N>();
        let (src, _) = src.as_chunks::<N>();
        let done = dst.len() * N;
        match op {
            Update::Add => {
                for (d, x) in dst.iter_mut().zip(src) {
                    store(d, correct(sub(add(load(d), load(x)), p), p));
                }
            }
            Update::Sub => {
                for (d, x) in dst.iter_mut().zip(src) {
                    store(d, correct(sub(load(d), load(x)), p));
                }
            }
            Update::Scale(factor) => {
                for d in dst {
                    store(d, product(d, factor, prime, p));
                }
            }
            Update::Accumulate(c) => {
                let value = splat(c);
                for (d, x) in dst.iter_mut().zip(src) {
                    store(d, accumulate(load(d), load(x), value));
                }
            }
            Update::Fma(factor) => {
                for (d, x) in dst.iter_mut().zip(src) {
                    let t = product(x, factor, prime, p);
                    store(d, correct(sub(add(load(d), t), p), p));
                }
            }
        }
        done
    }

    // Exact 32x32 widening multiply-add needs no floating-point rounding
    // assumptions. Neither ISA has packed 64x64 -> high64; use native
    // scalar high multiplies there, with packed reduction and addition.
    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
    fn product(x: &[u64; N], factor: Multiplier, prime: u64, p: Vector) -> Vector {
        let lazy = if prime <= u64::from(u32::MAX) {
            small_product(load(x), factor.c, factor.quotient, p)
        } else {
            load(&x.map(|v| factor.lazy(v, prime)))
        };
        correct(sub(lazy, p), p)
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
    pub(super) fn dot(lhs: &[u64], rhs: &[u64], p: u64) -> u128 {
        let (a, tail_a) = lhs.as_chunks::<N>();
        let (b, tail_b) = rhs.as_chunks::<N>();
        let terms = super::word_capacity(p) as usize;
        let mut total = 0_u128;
        for (x, y) in a.chunks(terms).zip(b.chunks(terms)) {
            let mut sum = splat(0);
            for (u, v) in x.iter().zip(y) {
                sum = accumulate(sum, load(u), load(v));
            }
            let mut lanes = [0; N];
            store(&mut lanes, sum);
            total += lanes.into_iter().map(u128::from).sum::<u128>();
        }
        total
            + tail_a
                .iter()
                .zip(tail_b)
                .map(|(&x, &y)| u128::from(x * y))
                .sum::<u128>()
    }

    #[cfg_attr(target_arch = "aarch64", target_feature(enable = "neon"))]
    #[cfg_attr(target_arch = "x86_64", target_feature(enable = "avx2"))]
    pub(super) fn butterfly<const TRANSPOSE: bool>(
        left: &mut [u64],
        right: &mut [u64],
        bound: u64,
        factor: Multiplier,
    ) -> usize {
        let p = splat(bound);
        let (left, _) = left.as_chunks_mut::<N>();
        let (right, _) = right.as_chunks_mut::<N>();
        let done = left.len() * N;
        for (a, b) in left.iter_mut().zip(right) {
            let x = load(a);
            let t = if TRANSPOSE {
                load(b)
            } else {
                product(b, factor, bound, p)
            };
            store(a, correct(sub(add(x, t), p), p));
            store(b, correct(sub(x, t), p));
            if TRANSPOSE {
                store(b, product(b, factor, bound, p));
            }
        }
        done
    }

    #[cfg(target_arch = "aarch64")]
    mod backend {
        use std::arch::aarch64::*;

        pub(super) const N: usize = 2;
        pub(super) type Vector = uint64x2_t;

        #[target_feature(enable = "neon")]
        pub(super) fn load(src: &[u64; N]) -> Vector {
            // SAFETY: the array contains exactly two initialized u64 lanes.
            unsafe { vld1q_u64(src.as_ptr()) }
        }

        #[target_feature(enable = "neon")]
        pub(super) fn store(dst: &mut [u64; N], value: Vector) {
            // SAFETY: the array grants exclusive access to both output lanes.
            unsafe { vst1q_u64(dst.as_mut_ptr(), value) }
        }

        #[target_feature(enable = "neon")]
        pub(super) fn splat(x: u64) -> Vector {
            vdupq_n_u64(x)
        }

        #[target_feature(enable = "neon")]
        pub(super) fn add(x: Vector, y: Vector) -> Vector {
            vaddq_u64(x, y)
        }

        #[target_feature(enable = "neon")]
        pub(super) fn sub(x: Vector, y: Vector) -> Vector {
            vsubq_u64(x, y)
        }

        #[target_feature(enable = "neon")]
        pub(super) fn correct(x: Vector, p: Vector) -> Vector {
            let negative = vcltzq_s64(vreinterpretq_s64_u64(x));
            vaddq_u64(x, vandq_u64(negative, p))
        }

        #[target_feature(enable = "neon")]
        pub(super) fn accumulate(sum: Vector, x: Vector, y: Vector) -> Vector {
            vmlal_u32(sum, vmovn_u64(x), vmovn_u64(y))
        }

        #[target_feature(enable = "neon")]
        pub(super) fn small_product(x: Vector, c: u64, pre: u64, p: Vector) -> Vector {
            let x = vmovn_u64(x);
            let q = vshrn_n_u64::<32>(vmull_n_u32(x, pre as u32));
            vmlsl_u32(vmull_n_u32(x, c as u32), q, vmovn_u64(p))
        }
    }

    #[cfg(target_arch = "x86_64")]
    mod backend {
        use std::arch::x86_64::*;

        pub(super) const N: usize = 4;
        pub(super) type Vector = __m256i;

        #[target_feature(enable = "avx2")]
        pub(super) fn load(src: &[u64; N]) -> Vector {
            // SAFETY: loadu accepts an unaligned 32-byte initialized array.
            unsafe { _mm256_loadu_si256(src.as_ptr().cast()) }
        }

        #[target_feature(enable = "avx2")]
        pub(super) fn store(dst: &mut [u64; N], value: Vector) {
            // SAFETY: storeu accepts an unaligned, exclusive 32-byte array.
            unsafe { _mm256_storeu_si256(dst.as_mut_ptr().cast(), value) }
        }

        #[target_feature(enable = "avx2")]
        pub(super) fn splat(x: u64) -> Vector {
            _mm256_set1_epi64x(x as i64)
        }

        #[target_feature(enable = "avx2")]
        pub(super) fn add(x: Vector, y: Vector) -> Vector {
            _mm256_add_epi64(x, y)
        }

        #[target_feature(enable = "avx2")]
        pub(super) fn sub(x: Vector, y: Vector) -> Vector {
            _mm256_sub_epi64(x, y)
        }

        #[target_feature(enable = "avx2")]
        pub(super) fn correct(x: Vector, p: Vector) -> Vector {
            let negative = _mm256_cmpgt_epi64(_mm256_setzero_si256(), x);
            add(x, _mm256_and_si256(negative, p))
        }

        #[target_feature(enable = "avx2")]
        pub(super) fn accumulate(sum: Vector, x: Vector, y: Vector) -> Vector {
            add(sum, _mm256_mul_epu32(x, y))
        }

        #[target_feature(enable = "avx2")]
        pub(super) fn small_product(x: Vector, c: u64, pre: u64, p: Vector) -> Vector {
            let q = _mm256_srli_epi64::<32>(_mm256_mul_epu32(x, splat(pre)));
            sub(_mm256_mul_epu32(x, splat(c)), _mm256_mul_epu32(q, p))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modular::ff_kernel::splitmix64;

    fn primes() -> [u64; 9] {
        [
            2,
            101,
            16_777_213,
            998_244_353,
            4_294_967_291,
            (1..(1 << 50)).rev().find(|&p| is_prime_u64(p)).unwrap(),
            (449 << 53) + 1,
            9_223_372_036_854_775_783,
            18_446_744_073_709_551_557,
        ]
    }

    #[test]
    fn barrett_matches_division_for_arbitrary_double_words() {
        let mut seed = 0;
        for p in primes() {
            let field = Zp64::new(p).unwrap();
            let m = u128::from(p);
            let check = |x| assert_eq!(field.reduce_wide(x), (x % m) as u64, "p={p}, x={x}");
            for x in [
                0,
                1,
                m - 1,
                m,
                m + 1,
                m * m - 1,
                m * m,
                u128::MAX - 1,
                u128::MAX,
            ] {
                check(x);
            }
            for _ in 0..4096 {
                let a = splitmix64(&mut seed);
                let b = splitmix64(&mut seed);
                check((u128::from(a) << 64) | u128::from(b));
                assert_eq!(field.normalize(a), a % p);
                let (x, y) = (a % p, b % p);
                let expected = ((u128::from(x) * u128::from(y)) % m) as u64;
                assert_eq!(field.mul(x, y), expected);
                assert_eq!(field.multiplier(y).apply(x, p), expected);
            }
        }
    }

    #[test]
    fn vector_kernels_match_exact_residues_across_alignment_and_tail_boundaries() {
        let mut seed = 0;
        for p in primes() {
            let f = Zp64::new(p).unwrap();
            let mut row = || {
                (0..4102)
                    .map(|i| match i % 11 {
                        0 => 0,
                        1 => 1,
                        2 | 3 => p - 1,
                        4 => p / 2,
                        _ => splitmix64(&mut seed) % p,
                    })
                    .collect::<Vec<_>>()
            };
            let (left, right) = (row(), row());
            for len in [0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 127, 256, 4099] {
                let (x, y) = (&left[1..=len], &right[2..2 + len]);
                let pair = |op: fn(Zp64, u64, u64) -> u64| {
                    x.iter()
                        .zip(y)
                        .map(|(&a, &b)| op(f, a, b))
                        .collect::<Vec<_>>()
                };
                let mut out = x.to_vec();
                f.vec_add_mod(&mut out, y);
                assert_eq!(out, pair(Zp64::add));
                out.copy_from_slice(x);
                f.vec_sub_mod(&mut out, y);
                assert_eq!(out, pair(Zp64::sub));
                assert_eq!(
                    f.dot_product_mod(x, y),
                    pair(Zp64::mul).into_iter().fold(0, |s, t| f.add(s, t))
                );
                for c in [0, 1, p / 2, p - 1] {
                    let mut scaled = y.to_vec();
                    f.vec_mul_scalar_mod(&mut scaled, c);
                    assert!(scaled.iter().zip(y).all(|(&a, &b)| a == f.mul(b, c)));
                    let mut mac = x.to_vec();
                    f.vec_fma_mod(&mut mac, y, c);
                    let (mut a, mut b) = (x.to_vec(), y.to_vec());
                    f.ntt_butterfly(&mut a, &mut b, c);
                    assert_eq!(a, mac);
                    for i in 0..len {
                        assert_eq!(a[i], f.add(x[i], scaled[i]));
                        assert_eq!(b[i], f.sub(x[i], scaled[i]));
                    }
                    a.copy_from_slice(x);
                    b.copy_from_slice(y);
                    f.ntt_butterfly_transpose(&mut a, &mut b, c);
                    assert_eq!(a, pair(Zp64::add));
                    assert!(b.iter().zip(&out).all(|(&u, &v)| u == f.mul(v, c)));
                }
            }
            let max = vec![p - 1; 16_387];
            assert_eq!(f.dot_product_mod(&max, &max), f.normalize(max.len() as u64));
        }
    }

    #[test]
    fn deferred_updates_fill_the_last_safe_word_without_wrapping() {
        for p in [998_244_353, 4_294_967_291] {
            let field = Zp64::new(p).unwrap();
            let max = p - 1;
            let terms = ((u64::MAX - max) / (max * max)) as usize;
            assert!(field.products_fit_word(terms));
            assert!(!field.products_fit_word(terms + 1));
            let mut row = [max; 67];
            let src = row;
            for _ in 0..terms {
                field.vec_accumulate_word(&mut row, &src, max);
            }
            assert_eq!(row, [max + terms as u64 * max * max; 67]);
        }
    }

    #[test]
    #[should_panic(expected = "assertion `left == right` failed")]
    fn mismatched_rows_are_not_silently_truncated() {
        Zp64::new(101)
            .unwrap()
            .vec_fma_mod(&mut [0; 31], &[0; 32], 2);
    }

    #[test]
    #[ignore = "release throughput comparison; run with --ignored --nocapture"]
    fn vector_throughput() {
        use std::{hint::black_box, time::Instant};
        for p in primes().into_iter().skip(2) {
            let field = Zp64::new(p).unwrap();
            for len in [256, 4096, 65_536] {
                let rounds = (1 << 21) / len;
                let mut seed = p;
                let src: Vec<_> = (0..len).map(|_| splitmix64(&mut seed) % p).collect();
                let c = p / 3;
                let run = |batch| {
                    let mut dst = src.clone();
                    let start = Instant::now();
                    for _ in 0..rounds {
                        if batch {
                            field.vec_fma_mod(black_box(&mut dst), black_box(&src), c);
                        } else {
                            for (a, &b) in black_box(&mut dst).iter_mut().zip(black_box(&src)) {
                                *a = field.add(*a, field.mul(b, c));
                            }
                        }
                    }
                    (start.elapsed(), dst)
                };
                let mut fast = [std::time::Duration::ZERO; 5];
                let mut scalar = fast;
                for i in 0..fast.len() {
                    let (first, a) = run(i % 2 == 0);
                    let (second, b) = run(i % 2 != 0);
                    assert_eq!(a, b);
                    (fast[i], scalar[i]) = if i % 2 == 0 {
                        (first, second)
                    } else {
                        (second, first)
                    };
                }
                fast.sort_unstable();
                scalar.sort_unstable();
                eprintln!("p={p} n={len}: FMA {:?}, scalar {:?}", fast[2], scalar[2]);
            }
        }
    }

    #[test]
    fn field_operations_agree_with_exact_arithmetic_at_full_width() {
        let p = 18_446_744_073_709_551_557;
        let field = Zp64::new(p).unwrap();
        let p128 = u128::from(p);
        assert_eq!(field.normalize(u64::MAX), 58);
        for a in [0, 1, 2, p / 2, p - 2, p - 1] {
            for b in [0, 1, 2, p / 2, p - 2, p - 1] {
                let (a128, b128) = (u128::from(a), u128::from(b));
                assert_eq!(u128::from(field.add(a, b)), (a128 + b128) % p128);
                assert_eq!(u128::from(field.sub(a, b)), (a128 + p128 - b128) % p128);
                assert_eq!(u128::from(field.mul(a, b)), (a128 * b128) % p128);
                assert_eq!(u128::from(field.neg(a)), (p128 - a128) % p128);
                if b != 0 {
                    assert_eq!(field.div(field.mul(a, b), b), Some(a));
                }
            }
            assert_eq!(field.pow(a, 0), 1);
            assert_eq!(field.pow(a, 3), field.mul(field.mul(a, a), a));
        }
        assert_eq!(field.inv(0), None);
        assert_eq!(field.div(1, 0), None);
        assert_eq!(Zp64::new(u64::MAX), None);
        assert_eq!(Zp64::new(1), None);
        assert_eq!(Zp64::new(2).unwrap().inv(1), Some(1));
    }

    #[test]
    fn batch_inversion_matches_scalar_inversion_and_rejects_zero_atomically() {
        let field = Zp64::new(large_primes(1).next().unwrap()).unwrap();
        let original = [1, 42, 4_294_967_291, field.characteristic() - 1];
        let mut batch = original;
        assert_eq!(field.batch_inv(&mut batch), Some(()));
        assert_eq!(batch, original.map(|value| field.inv(value).unwrap()));
        let mut with_zero = [1, 0, 3];
        assert_eq!(field.batch_inv(&mut with_zero), None);
        assert_eq!(with_zero, [1, 0, 3]);
        assert_eq!(field.batch_inv(&mut []), Some(()));
    }

    #[test]
    fn bigint_reduction_agrees_with_exact_remainders_for_signed_multilimb_values() {
        use num_traits::ToPrimitive;

        for prime in [
            2,
            101,
            9_223_372_036_854_775_783,
            18_446_744_073_709_551_557,
        ] {
            let field = Zp64::new(prime).unwrap();
            let modulus = BigInt::from(prime);
            let large = (BigInt::from(u64::MAX) << 241_usize) + BigInt::from(u64::MAX);
            for value in [BigInt::from(0), modulus.clone(), large.clone(), -large] {
                let reference = ((&value % &modulus + &modulus) % &modulus)
                    .to_u64()
                    .unwrap();
                assert_eq!(field.reduce_bigint(&value), reference);
            }
        }
    }

    #[test]
    fn large_primes_are_deterministic_distinct_and_in_range() {
        let primes: Vec<_> = large_primes(32).collect();
        assert_eq!(primes.len(), 32);
        assert_eq!(primes[0], 9_223_372_036_854_775_783);
        assert!(
            primes
                .iter()
                .all(|&prime| (1 << 62) < prime && prime < (1 << 63))
        );
        assert!(primes.windows(2).all(|pair| pair[0] > pair[1]));
        assert!(primes.iter().copied().eq(large_primes(32)));
        assert_eq!(large_primes(0).next(), None);
    }
}
