//! Exact signed convolution with independent power-of-two transforms and
//! balanced mixed-radix reconstruction. A worker reuses its wide digit scratch.

use std::borrow::Cow;

use rayon::prelude::*;

use super::{
    PackedMonomial, PolynomialError, SmallInt, Term,
    accumulator::{Accumulator, I256},
};

// Each p = q * 2^s + 1 has prime q and primitive root 3. Increasing p
// keeps every earlier balanced Garner digit in (-p/2, p/2).
const PRIMES: [u64; 4] = [
    (163 << 54) + 1,
    (419 << 53) + 1,
    (449 << 53) + 1,
    (29 << 57) + 1,
];
const GENERATOR: u64 = 3;
// The input bound already includes a sign bit: |c| < 2^(bits-1).
// Thus a prefix product P > 2^bits suffices for centered reconstruction.
const SIGNED_BITS: [u64; 4] = [61, 123, 184, 246];
// The first image can use the SIMD 32x32 -> 64 Shoup butterflies. Keep
// larger primes after it so balanced Garner digits always fit the next field.
const SMALL: u64 = (15 << 27) + 1;
const MIXED: [u64; 4] = [SMALL, PRIMES[1], PRIMES[2], PRIMES[3]];
const MIXED_BITS: [u64; 4] = [30, 92, 154, 216];
const MAX_WORKSPACE_BYTES: usize = 512 << 20;
// Even a single image needs two operands and a twiddle table.
pub(super) const MAX_LEN: usize = 1 << (MAX_WORKSPACE_BYTES / (3 * size_of::<u64>())).ilog2();
pub(super) const MAX_DIRECT_PAIRS: usize = 1 << 26;
const PARALLEL_LEN: usize = 1 << 14;

pub(super) struct Plan {
    size: usize,
    len: usize,
    primes: Cow<'static, [u64]>,
}

impl Plan {
    pub(super) fn new(
        size: usize,
        bits: u64,
        pairs: usize,
    ) -> Result<Option<Self>, PolynomialError> {
        if size < 2 {
            return Ok(None);
        }
        // Oversized sparse grids may still be cheap to multiply directly. A
        // dense job must not silently turn into billions of scalar products.
        if size - 1 > MAX_LEN {
            return direct_or_limit(pairs, size);
        }
        let primes = match SIGNED_BITS.iter().position(|&limit| bits <= limit) {
            Some(index) => index + 1,
            None => {
                let extra = (bits - SIGNED_BITS[3]).div_ceil(61);
                usize::try_from(extra + 4)
                    .map_err(|_| PolynomialError::ResourceLimit("NTT prime count".into()))?
            }
        };
        // For degree N a power of two, only the leading coefficient wraps
        // onto the constant. Recover it directly instead of padding to 2N.
        let len = (size - 1).max(2).next_power_of_two();
        // Compare butterflies to scalar MACs. Above four primes even a single
        // direct product needs multiple limbs; charge proportionally to width.
        // The single-image crossover on the 1024-point density probe lies
        // between 16,900 and 29,929 pairs; 2.5 N log2(N) predicts 25,600.
        let transform = (5 * len / 2)
            .saturating_mul(len.ilog2() as usize)
            .saturating_mul(primes);
        let direct = if bits <= 126 {
            pairs
        } else {
            pairs.saturating_mul(2).saturating_mul(primes.max(4))
        };
        if transform > direct && pairs <= MAX_DIRECT_PAIRS {
            return Ok(None);
        }
        // Worst case, all images transform concurrently. Include both inputs,
        // twiddles, per-image inverse tables and a digit buffer per worker.
        let words = primes.saturating_mul((3 * len).saturating_add(primes));
        if words > MAX_WORKSPACE_BYTES / size_of::<u64>() {
            return Err(PolynomialError::ResourceLimit(format!(
                "NTT workspace for {primes} primes at length {len} exceeds {MAX_WORKSPACE_BYTES} bytes"
            )));
        }
        Ok(Some(Self {
            size,
            len,
            primes: transform_primes(primes, bits)?,
        }))
    }

    pub(super) fn multiply<U: FnMut(usize) -> PackedMonomial + Send + Clone>(
        self,
        left: &[Term],
        right: &[Term],
        pack: impl Fn(&PackedMonomial) -> usize + Sync,
        unpack: U,
    ) -> Result<Vec<Term>, symrs_core::Cancelled> {
        // Input streams descend in the Kronecker order, so the top digit
        // is the product of their first terms. Both operands have positive
        // degree in the folded case; every input index is still below N.
        let leading = (self.size > self.len).then(|| {
            debug_assert_eq!(pack(&left[0].monomial) + pack(&right[0].monomial), self.len);
            left[0].coefficient.mul(&right[0].coefficient)
        });
        let image = |i| Image::convolve(i, &self.primes, self.len, left, right, &pack);
        let images =
            if self.primes.len() > 1 && self.len >= 1024 && rayon::current_num_threads() > 1 {
                let active = symrs_core::ActiveCancellation::snapshot();
                (0..self.primes.len())
                    .into_par_iter()
                    .map(|i| active.enter(|| image(i)))
                    .collect::<Result<Vec<_>, _>>()?
            } else {
                (0..self.primes.len())
                    .map(image)
                    .collect::<Result<Vec<_>, _>>()?
            };
        // The transposed butterfly network computes N times the reversed
        // cyclic result. Scaling is fused into the pointwise product below.
        let mut state = (unpack, Vec::new());
        let decode = |(unpack, digits): &mut (U, Vec<i64>), key| {
            let coefficient = if key == self.len {
                leading.as_ref().expect("folded leading term").clone()
            } else {
                let index = (self.len - key) & (self.len - 1);
                let value = if images.len() <= PRIMES.len() {
                    reconstruct(&images, &self.primes, index)
                } else {
                    reconstruct_wide(&images, &self.primes, index, digits)
                };
                // The cyclic sum still has at most one summand per row.
                match &leading {
                    Some(top) if key == 0 => value.sub(top),
                    _ => value,
                }
            };
            (!coefficient.is_zero()).then(|| Term {
                monomial: unpack(key),
                coefficient,
            })
        };
        let terms = if self.size >= PARALLEL_LEN && rayon::current_num_threads() > 1 {
            (0..self.size)
                .into_par_iter()
                .rev()
                .with_min_len(1024)
                .map_with(state, decode)
                .flatten_iter()
                .collect()
        } else {
            (0..self.size)
                .rev()
                .filter_map(|key| decode(&mut state, key))
                .collect()
        };
        symrs_core::check_cancelled()?;
        Ok(terms)
    }
}

fn direct_or_limit(pairs: usize, size: usize) -> Result<Option<Plan>, PolynomialError> {
    if pairs > MAX_DIRECT_PAIRS {
        return Err(PolynomialError::ResourceLimit(format!(
            "dense grid of {size} entries requires {pairs} direct products (limit {MAX_DIRECT_PAIRS})"
        )));
    }
    Ok(None)
}

fn transform_primes(count: usize, bits: u64) -> Result<Cow<'static, [u64]>, PolynomialError> {
    if count <= PRIMES.len() {
        let primes = if bits <= MIXED_BITS[count - 1] {
            &MIXED
        } else {
            &PRIMES
        };
        return Ok(Cow::Borrowed(&primes[..count]));
    }
    // Keep primes increasing and below 2^62 for balanced Garner and lazy
    // Montgomery arithmetic. p = 1 + k*2^32 with k ≡ 1 mod 3 gives p ≡ 5
    // mod 12, so 3 is a nonsquare and supplies the full two-power order.
    // Proth certification: k < 2^32, so 3^((p-1)/2) = -1 mod p also
    // proves primality. Every prime divisor would be 1 mod 2^32, while
    // the product of two such divisors exceeds the candidate.
    let start = (PRIMES[3] >> 32) + 1;
    let candidates = (start..1_u64 << 30)
        .take_while(|_| symrs_core::check_cancelled().is_ok())
        .filter(|k| k % 3 == 1)
        .map(|k| (k << 32) + 1)
        .filter(|&p| power(GENERATOR, (p - 1) / 2, p) == p - 1);
    let fields: Vec<_> = PRIMES.into_iter().chain(candidates).take(count).collect();
    if fields.len() != count {
        symrs_core::check_cancelled()?;
        return Err(PolynomialError::ResourceLimit(
            "NTT prime stream exhausted".into(),
        ));
    }
    Ok(Cow::Owned(fields))
}

fn reconstruct_wide(
    images: &[Image],
    primes: &[u64],
    index: usize,
    digits: &mut Vec<i64>,
) -> SmallInt {
    digits.clear();
    for image in images {
        digits.push(image.digit(index, digits));
    }
    // The top four digits still fit the fixed-width accumulator. Only the
    // remaining Horner steps need arbitrary precision.
    let split = digits.len() - PRIMES.len();
    let high = I256::from_mixed_radix(&digits[split..], &primes[split..]);
    let mut value = I256::finish(high).into_bigint();
    for i in (0..split).rev() {
        value *= primes[i];
        value += digits[i];
    }
    SmallInt::from(value)
}

fn reconstruct(images: &[Image], primes: &[u64], index: usize) -> SmallInt {
    let first = images[0].digit(index, &[]);
    if images.len() == 1 {
        return SmallInt::from(first);
    }
    let second = images[1].digit(index, &[first]);
    if images.len() == 2 {
        return i128::finish(i128::from(first) + i128::from(primes[0]) * i128::from(second));
    }
    let mut digits = [first, second, 0, 0];
    for i in 2..images.len() {
        digits[i] = images[i].digit(index, &digits[..i]);
    }
    I256::finish(I256::from_mixed_radix(&digits[..images.len()], primes))
}

struct Image {
    values: Vec<u64>,
    prime: u64,
    inverses: Vec<u64>,
}

impl Image {
    fn convolve(
        i: usize,
        primes: &[u64],
        len: usize,
        left: &[Term],
        right: &[Term],
        pack: &(impl Fn(&PackedMonomial) -> usize + Sync),
    ) -> Result<Self, symrs_core::Cancelled> {
        symrs_core::check_cancelled()?;
        let prime = primes[i];
        let roots = twiddles(prime, len);
        let forward = |terms: &[Term]| {
            let mut values = vec![0; len];
            for term in terms {
                values[pack(&term.monomial)] = residue(&term.coefficient, prime);
            }
            transform::<false>(&mut values, &roots, prime)?;
            Ok::<_, symrs_core::Cancelled>(values)
        };
        let (mut values, other) = if std::ptr::eq(left, right) {
            (forward(left)?, None)
        } else if len >= PARALLEL_LEN && rayon::current_num_threads() > 1 {
            let active = symrs_core::ActiveCancellation::snapshot();
            let (a, b) = rayon::join(
                || active.enter(|| forward(left)),
                || active.enter(|| forward(right)),
            );
            (a?, Some(b?))
        } else {
            (forward(left)?, Some(forward(right)?))
        };
        if prime == SMALL {
            // N divides p-1; -(p-1)/N is the inverse of N in the field.
            let scale = SMALL - (SMALL - 1) / len as u64;
            for (j, x) in values.iter_mut().enumerate() {
                let y = other.as_ref().map_or(*x, |rhs| rhs[j]);
                *x = (*x * y % SMALL) * scale % SMALL;
            }
        } else {
            // Two Montgomery products divide by R^2. Fold R^2/N into one
            // multiplier so inputs, spectra and output stay in ordinary residues.
            let scale = ((1u128 << (128 - len.ilog2())) % u128::from(prime)) as u64;
            for (j, x) in values.iter_mut().enumerate() {
                let y = other.as_ref().map_or(*x, |rhs| rhs[j]);
                *x = montgomery(montgomery(*x, y, prime), scale, prime);
            }
        }
        transform::<true>(&mut values, &roots, prime)?;

        let mut inverses = vec![0; i];
        for (inv, &p) in inverses.iter_mut().zip(&primes[..i]) {
            *inv = to_montgomery(power(p, prime - 2, prime), prime);
        }
        Ok(Self {
            values,
            prime,
            inverses,
        })
    }

    // The balanced digits span exactly [-(P-1)/2, (P-1)/2] for product P.
    // Subtract and divide out the known low digits in the current field.
    fn digit(&self, index: usize, lower: &[i64]) -> i64 {
        let p = self.prime;
        let mut r = reduce(self.values[index], p);
        for (&d, &inv) in lower.iter().zip(&self.inverses) {
            let delta = (r + p).wrapping_sub(d as u64);
            r = reduce(montgomery(delta, inv, p), p);
        }
        if r > p / 2 {
            r as i64 - p as i64
        } else {
            r as i64
        }
    }
}

// The first 2^j entries give the 2^(j+1)-th roots in bit-reversed
// order. Doubling a table only requires one multiplication per new root.
fn twiddles(p: u64, len: usize) -> Vec<u64> {
    let mut roots = vec![0; len / 2];
    roots[0] = if p == SMALL { 1 } else { to_montgomery(1, p) };
    let mut count = 1;
    while count < roots.len() {
        let exponent = (p - 1) / (4 * count as u64);
        let (known, new) = roots.split_at_mut(count);
        if p == SMALL {
            let factor = small_root(exponent);
            for (dst, &src) in new.iter_mut().zip(known.iter()) {
                *dst = src * factor % SMALL;
            }
        } else {
            let factor = to_montgomery(power(GENERATOR, exponent, p), p);
            for (dst, &src) in new.iter_mut().zip(known.iter()) {
                *dst = montgomery(src, factor, p);
            }
        }
        count *= 2;
    }
    roots
}

fn transform<const TRANSPOSE: bool>(
    values: &mut [u64],
    roots: &[u64],
    p: u64,
) -> Result<(), symrs_core::Cancelled> {
    if p == SMALL {
        return ntt_layers::<TRANSPOSE>(values, roots, narrow_layer::<TRANSPOSE>);
    }
    ntt_layers::<TRANSPOSE>(values, roots, |left, right, w| {
        for (a, b) in left.iter_mut().zip(right) {
            let t = if TRANSPOSE { *b } else { montgomery(*b, w, p) };
            let diff = reduce(*a + 2 * p - t, 2 * p);
            *a = reduce(*a + t, 2 * p);
            *b = if TRANSPOSE {
                montgomery(diff, w, p)
            } else {
                diff
            };
        }
    })
}

// Split every 31-bit product into two widening multiplies by constants.
// With q=floor(w*2^32/p), floor(x*q/2^32) underestimates x*w/p by
// less than one for x<p. The remainder is below 2p, hence fits in u32.
#[inline]
fn narrow_layer<const TRANSPOSE: bool>(left: &mut [u64], right: &mut [u64], w: u64) {
    let quotient = (w << 32) / SMALL;
    let product = |x: u64| reduce(x * w - ((x * quotient) >> 32) * SMALL, SMALL);
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    let (left, right) = {
        let (a, tail_a) = left.as_chunks_mut::<4>();
        let (b, tail_b) = right.as_chunks_mut::<4>();
        for (x, y) in a.iter_mut().zip(b) {
            // SAFETY: this block is compiled only for targets enabling NEON.
            unsafe { narrow_block::<TRANSPOSE>(x, y, w as u32, quotient as u32) };
        }
        (tail_a, tail_b)
    };
    for (x, y) in left.iter_mut().zip(right) {
        let t = if TRANSPOSE { *y } else { product(*y) };
        let diff = reduce(*x + SMALL - t, SMALL);
        *x = reduce(*x + t, SMALL);
        *y = if TRANSPOSE { product(diff) } else { diff };
    }
}

// Four packed 32-bit residues fit one NEON register. Widen only for the
// high halves of x*q; the low halves of x*w - floor(x*q/2^32)*p suffice.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
#[target_feature(enable = "neon")]
fn narrow_block<const TRANSPOSE: bool>(
    left: &mut [u64; 4],
    right: &mut [u64; 4],
    w: u32,
    quotient: u32,
) {
    use std::arch::aarch64::*;
    let load = |a: &[u64; 4]| {
        // SAFETY: two consecutive 128-bit reads cover exactly four u64s.
        unsafe {
            let lo = vld1q_u64(a.as_ptr());
            let hi = vld1q_u64(a.as_ptr().add(2));
            vmovn_high_u64(vmovn_u64(lo), hi)
        }
    };
    let store = |a: &mut [u64; 4], x: uint32x4_t| {
        // SAFETY: widening the two halves writes exactly four u64s.
        unsafe {
            vst1q_u64(a.as_mut_ptr(), vmovl_u32(vget_low_u32(x)));
            vst1q_u64(a.as_mut_ptr().add(2), vmovl_high_u32(x));
        }
    };
    let p = vdupq_n_u32(SMALL as u32);
    let correct = |x| vminq_u32(x, vsubq_u32(x, p));
    let product = |x| {
        let lo = vmull_n_u32(vget_low_u32(x), quotient);
        let hi = vmull_high_n_u32(x, quotient);
        let q = vshrn_high_n_u64::<32>(vshrn_n_u64::<32>(lo), hi);
        correct(vmlsq_u32(vmulq_n_u32(x, w), q, p))
    };
    let a = load(left);
    let b = load(right);
    let t = if TRANSPOSE { b } else { product(b) };
    let diff = correct(vsubq_u32(vaddq_u32(a, p), t));
    store(left, correct(vaddq_u32(a, t)));
    store(right, if TRANSPOSE { product(diff) } else { diff });
}

fn small_root(mut exponent: u64) -> u64 {
    let mut x = 31;
    let mut root = 1;
    while exponent != 0 {
        if exponent & 1 != 0 {
            root = root * x % SMALL;
        }
        x = x * x % SMALL;
        exponent >>= 1;
    }
    root
}

/// Bit-reversed twiddles shared by ordinary and lazy Montgomery transforms.
pub(crate) fn ntt_layers<const TRANSPOSE: bool>(
    values: &mut [u64],
    roots: &[u64],
    butterfly: impl Fn(&mut [u64], &mut [u64], u64) + Sync,
) -> Result<(), symrs_core::Cancelled> {
    let n = values.len();
    for stage in 0..n.ilog2() {
        symrs_core::check_cancelled()?;
        let width = if TRANSPOSE { 2 << stage } else { n >> stage };
        let apply = |(i, block): (usize, &mut [u64])| {
            let (left, right) = block.split_at_mut(width / 2);
            butterfly(left, right, roots[i]);
        };
        if n >= PARALLEL_LEN && width < n && rayon::current_num_threads() > 1 {
            values
                .par_chunks_exact_mut(width)
                .with_min_len((4096 / width).max(1))
                .enumerate()
                .for_each(apply);
        } else {
            values.chunks_exact_mut(width).enumerate().for_each(apply);
        }
    }
    Ok(())
}

fn residue(value: &SmallInt, p: u64) -> u64 {
    let r = value.map_integer(
        |x| x.unsigned_abs() % p,
        |x| {
            x.iter_u64_digits().rev().fold(0u128, |r, limb| {
                ((r << 64) | u128::from(limb)) % u128::from(p)
            }) as u64
        },
    );
    if value.is_negative() && r != 0 {
        p - r
    } else {
        r
    }
}

fn to_montgomery(x: u64, p: u64) -> u64 {
    ((u128::from(x) << 64) % u128::from(p)) as u64
}

fn power(mut x: u64, mut exponent: u64, p: u64) -> u64 {
    let mut result = 1;
    x = to_montgomery(x, p);
    while exponent != 0 {
        if exponent & 1 != 0 {
            result = montgomery(result, x, p);
        }
        x = montgomery(x, x, p);
        exponent >>= 1;
    }
    reduce(result, p)
}

#[inline]
fn reduce(x: u64, bound: u64) -> u64 {
    if x >= bound { x - bound } else { x }
}

// R = 2^64. Since (p-1)^2 is divisible by R, -p^-1 = p-2 mod R.
// For xy < 4p^2 < Rp this returns a lazy residue below 2p, and 4p
// still fits in u64 in the next butterfly.
#[inline]
fn montgomery(x: u64, y: u64, p: u64) -> u64 {
    let product = u128::from(x) * u128::from(y);
    let m = (product as u64).wrapping_mul(p - 2);
    ((product + u128::from(m) * u128::from(p)) >> 64) as u64
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;

    use super::*;
    use crate::{Zp64, number_theory::is_prime_u64};

    #[test]
    fn packed_butterflies_match_the_field_at_residue_boundaries() {
        let f = Zp64::new(SMALL).unwrap();
        for w in [0, 1, 2, SMALL / 2, SMALL - 1, small_root(31_079)] {
            for len in 1..=35 {
                let values = [0, SMALL - 1, SMALL / 2, SMALL - 2, 1, 2, SMALL / 2 + 1];
                let a: Vec<_> = (0..len).map(|i| values[i % values.len()]).collect();
                let b: Vec<_> = (0..len)
                    .map(|i| values[(i * 3 + 1) % values.len()])
                    .collect();
                for transpose in [false, true] {
                    let (mut x, mut y) = (a.clone(), b.clone());
                    if transpose {
                        narrow_layer::<true>(&mut x, &mut y, w);
                    } else {
                        narrow_layer::<false>(&mut x, &mut y, w);
                    }
                    for i in 0..len {
                        let t = if transpose { b[i] } else { f.mul(b[i], w) };
                        let diff = f.sub(a[i], t);
                        assert_eq!(x[i], f.add(a[i], t));
                        assert_eq!(y[i], if transpose { f.mul(diff, w) } else { diff });
                    }
                }
            }
        }
    }

    #[test]
    fn vector_image_capacity_and_folded_lengths_are_exact() {
        let f = Zp64::new(SMALL).unwrap();
        assert_eq!(f.pow(31, (SMALL - 1) / 2), SMALL - 1);
        assert!((SMALL - 1).trailing_zeros() >= MAX_LEN.ilog2());
        let mut product = BigInt::from(1);
        for (i, p) in MIXED.into_iter().enumerate() {
            product *= p;
            assert_eq!(MIXED_BITS[i], product.bits() - 1);
            let plan = Plan::new(2049, MIXED_BITS[i], usize::MAX).unwrap().unwrap();
            assert_eq!(plan.len, 2048);
            assert_eq!(&*plan.primes, &MIXED[..=i]);
            let full = Plan::new(2050, MIXED_BITS[i] + 1, usize::MAX)
                .unwrap()
                .unwrap();
            assert_eq!(full.len, 4096);
            assert_eq!(&*full.primes, &PRIMES[..=i]);
        }
    }

    #[test]
    fn primes_have_full_generator_order_and_certified_signed_capacity() {
        let mut product = BigInt::from(1);
        for (i, p) in PRIMES.into_iter().enumerate() {
            assert!(i == 0 || p > PRIMES[i - 1]);
            let field = Zp64::new(p).expect("deterministic u64 primality");
            let s = (p - 1).trailing_zeros();
            let q = (p - 1) >> s;
            assert!(s >= 32 && s >= MAX_LEN.ilog2());
            assert!(is_prime_u64(q));
            assert!(p < 1 << 62);
            assert_eq!(field.pow(GENERATOR, (p - 1) / 2), p - 1);
            assert_ne!(field.pow(GENERATOR, (p - 1) / q), 1);
            product *= p;
            assert_eq!(SIGNED_BITS[i], product.bits() - 1);
            let plan = Plan::new(1024, SIGNED_BITS[i], usize::MAX)
                .unwrap()
                .unwrap();
            assert_eq!(plan.primes.len(), i + 1);
        }
        for bits in [247, 308, 512, 1037, 2048] {
            let plan = Plan::new(1024, bits, usize::MAX).unwrap().unwrap();
            let mut product = BigInt::from(1);
            for &p in plan.primes.iter() {
                let field = Zp64::new(p).unwrap();
                assert!(p < 1 << 62 && (p - 1).trailing_zeros() >= 32);
                assert_eq!(field.pow(GENERATOR, (p - 1) / 2), p - 1);
                product *= p;
            }
            assert!(plan.primes.windows(2).all(|p| p[0] < p[1]));
            assert!(product.bits() > bits);
        }
        assert!(Plan::new((1 << 21) + 1, 60, usize::MAX).unwrap().is_some());
        // If direct multiplication exceeds its work budget but the transform
        // still fits, choose the NTT instead of rejecting a valid job.
        assert!(
            Plan::new(MAX_LEN, 60, MAX_DIRECT_PAIRS + 1)
                .unwrap()
                .is_some()
        );
        assert_eq!(
            Plan::new(MAX_LEN + 1, 16, usize::MAX).unwrap().unwrap().len,
            MAX_LEN
        );
        assert!(Plan::new(MAX_LEN + 1, 16, 1_000_000).unwrap().is_none());
        assert!(matches!(
            Plan::new(MAX_LEN + 2, 16, usize::MAX),
            Err(PolynomialError::ResourceLimit(_))
        ));
        assert!(matches!(
            Plan::new(MAX_LEN, 2048, usize::MAX),
            Err(PolynomialError::ResourceLimit(_))
        ));
    }

    #[test]
    fn parallel_images_inherit_the_deadline() {
        let plan = Plan::new(1_024, 100, usize::MAX).unwrap().unwrap();
        let operand = [Term {
            monomial: PackedMonomial::zero(1),
            coefficient: SmallInt::from(1),
        }];
        let result = symrs_core::with_timeout(std::time::Duration::ZERO, || {
            plan.multiply(
                &operand,
                &operand,
                |_| 0,
                |k| PackedMonomial::new(&[k as u32]),
            )
        });
        assert!(result.unwrap_err().is_timeout());
    }

    #[test]
    fn balanced_crt_recovers_both_ends_of_each_symmetric_interval() {
        for primes in [PRIMES, MIXED] {
            let mut product = BigInt::from(1);
            for (i, p) in primes.into_iter().enumerate() {
                product *= p;
                let half = &product >> 1u32;
                for x in [-&half, half, BigInt::from(-1), BigInt::from(1)] {
                    let term = |coefficient| Term {
                        coefficient,
                        monomial: PackedMonomial::zero(1),
                    };
                    let left = [term(SmallInt::from(x.clone()))];
                    let right = [term(SmallInt::from(1))];
                    let images = (0..=i)
                        .map(|j| Image::convolve(j, &primes, 2, &left, &right, &|_| 0).unwrap())
                        .collect::<Vec<_>>();
                    assert_eq!(reconstruct(&images, &primes, 0).to_bigint(), x);
                    assert!(reconstruct(&images, &primes, 1).is_zero());
                }
            }
        }
    }

    #[test]
    fn dense_signed_convolution_scales_across_the_four_prime_boundary() {
        use crate::{CompactPoly, Symbol};

        for n in [512usize, 1024, 4096] {
            // Compute the schoolbook convolution of q only once. By bilinearity
            // (a*q)(b*q) has exactly these signed coefficients times a*b.
            let q: Vec<i64> = (0..n).map(|i| if i % 7 < 3 { -1 } else { 1 }).collect();
            let mut reference = vec![0_i64; 2 * n - 1];
            for (offset, x) in q.iter().enumerate() {
                for (sum, y) in reference[offset..].iter_mut().zip(&q) {
                    *sum += x * y;
                }
            }
            let operand = |scale: &BigInt| CompactPoly {
                variables: vec![Symbol::new("x")],
                terms: q
                    .iter()
                    .enumerate()
                    .rev()
                    .map(|(i, sign)| Term {
                        monomial: PackedMonomial::new(&[i as u32]),
                        coefficient: SmallInt::from(scale * *sign),
                    })
                    .collect(),
            };
            let overhead = u64::from(n.ilog2()) + 1;
            let boundary = SIGNED_BITS[3] - overhead - 116;
            for (a, b) in [(116, boundary), (116, boundary + 1), (116, 117), (512, 512)] {
                let bits = a + b + overhead;
                let plan = Plan::new(reference.len(), bits, n * n)
                    .unwrap()
                    .expect("dense fast path");
                assert_eq!(plan.len, 2 * n);
                assert_eq!(plan.primes.len() <= 4, bits <= SIGNED_BITS[3]);
                assert!(plan.primes.len() * plan.len * (plan.len.ilog2() as usize) < n * n);
                let left = (BigInt::from(1) << a) - 1;
                let right = (BigInt::from(1) << b) - 1;
                let product = operand(&left).mul(&operand(&right)).unwrap();
                let coefficient = left * right;
                let expected: Vec<_> = reference
                    .iter()
                    .enumerate()
                    .rev()
                    .filter(|(_, s)| **s != 0)
                    .map(|(i, s)| Term {
                        monomial: PackedMonomial::new(&[i as u32]),
                        coefficient: SmallInt::from(&coefficient * *s),
                    })
                    .collect();
                assert_eq!(product.terms, expected, "n={n}, bits={bits}");
            }
        }
    }

    #[test]
    fn parallel_transform_layers_and_parallel_decode_preserve_order() {
        let count = PARALLEL_LEN / 2 + 1;
        let terms = (0..count)
            .rev()
            .map(|i| Term {
                monomial: PackedMonomial::new(&[i as u32]),
                coefficient: SmallInt::from(if i.is_multiple_of(2) { 1 } else { -1 }),
            })
            .collect::<Vec<_>>();
        let square = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    Plan::new(2 * count - 1, 18, count * count)
                        .unwrap()
                        .unwrap()
                        .multiply(
                            &terms,
                            &terms,
                            |m| m.exponent(0) as usize,
                            |k| PackedMonomial::new(&[k as u32]),
                        )
                        .unwrap()
                })
        };
        let product = square(4);
        assert_eq!(product, square(1));
        assert_eq!(product.len(), 2 * count - 1);
        for (i, term) in product.iter().rev().enumerate() {
            let v = (count - (count - 1).abs_diff(i)) as i64;
            assert_eq!(term.monomial.exponent(0), i as u32);
            assert_eq!(
                term.coefficient.as_i64(),
                Some(if i.is_multiple_of(2) { v } else { -v })
            );
        }
    }
}
