//! Exact dense series on canonical residues. A transform table is shared by
//! every Newton step or substitution block, never by different moduli.

use std::convert::Infallible;
use std::ops::Range;

use symrs_core::check_cancelled;

use super::{SeriesError, TruncatedPowerSeries, buffer, karatsuba};
use crate::{Zp64, linear::FieldRing, polynomial::ntt_mul::ntt_layers};

type ModResult<T> = Result<T, SeriesError<Infallible>>;

/// Fast operations on canonical residues in `[0, field.characteristic())`.
/// Products use radix-two NTT when supported and Karatsuba otherwise.
impl TruncatedPowerSeries<u64> {
    /// Product at the common precision.
    pub fn mul_mod(&self, rhs: &Self, field: Zp64) -> ModResult<Self> {
        let n = self.precision().min(rhs.precision());
        let plan = Products::new(field, n)?;
        plan.window(self.coefficients(), rhs.coefficients(), 0..n)
            .map(Self::new)
    }

    /// Reciprocal by Newton doubling, including in small characteristic.
    pub fn inv_mod(&self, field: Zp64) -> ModResult<Self> {
        let plan = Products::new(field, self.precision().div_ceil(2))?;
        plan.inverse(self.coefficients()).map(Self::new)
    }

    /// Formal logarithm with zero constant. Requires f(0) = 1 and invertible indices.
    pub fn log_mod(&self, field: Zp64) -> ModResult<Self> {
        if self.coefficients().first() != Some(&1) {
            return Err(SeriesError::InvalidConstant);
        }
        let n = self.precision();
        let mut out = reciprocal_indices(field, n)?;
        out[0] = 0;
        let mut negative = self.diff(&FieldRing(&field))?.into_coefficients();
        // Solve f·q = −f′. Negating the diagonal lets q and exp use the
        // same lower-triangular recurrence and batched integration weights.
        let plan = Products::new(field, n.div_ceil(2))?;
        plan.solve(&mut negative, &self.coefficients()[1..], 0, |_, c| {
            field.neg(c)
        })?;
        for (weight, c) in out[1..].iter_mut().zip(negative) {
            check_cancelled()?;
            *weight = field.neg(field.mul(*weight, c));
        }
        Ok(Self::new(out))
    }

    /// Formal exponential for f(0) = 0, with invertible indices 1 through n−1.
    pub fn exp_mod(&self, field: Zp64) -> ModResult<Self> {
        if self.coefficients().first() != Some(&0) {
            return Err(SeriesError::InvalidConstant);
        }
        let n = self.precision();
        let inverses = reciprocal_indices(field, n)?;
        let plan = Products::new(field, n.div_ceil(2))?;
        let derivative = self.diff(&FieldRing(&field))?;
        let mut out = buffer(n)?;
        out.resize(n, 0);
        out[0] = 1;
        plan.solve(&mut out, derivative.coefficients(), 0, |i, value| {
            field.mul(value, inverses[i])
        })?;
        Ok(Self::new(out))
    }

    /// Block substitution of an inner series with zero constant.
    pub fn compose_mod(&self, inner: &Self, field: Zp64) -> ModResult<Self> {
        let plan = Products::new(field, self.precision().min(inner.precision()))?;
        self.compose_by(
            inner,
            &FieldRing(&field),
            |a, b| plan.window(a, b, 0..a.len()),
            |dst, values, &c| {
                check_cancelled()?;
                field.vec_fma_mod(dst, values, c);
                Ok(())
            },
        )
    }
}

struct Products {
    field: Zp64,
    roots: Vec<u64>,
}

impl Products {
    fn new(field: Zp64, precision: usize) -> ModResult<Self> {
        check_cancelled()?;
        let half = precision
            .checked_next_power_of_two()
            .ok_or(SeriesError::Overflow)?;
        let order = (field.characteristic() - 1).trailing_zeros();
        let count = 1usize << half.ilog2().min(order.saturating_sub(1));
        let roots = if precision >= NTT_MIN && count >= NTT_MIN {
            twiddles(field, count)?
        } else {
            Vec::new()
        };
        Ok(Self { field, roots })
    }

    fn inverse(&self, f: &[u64]) -> ModResult<Vec<u64>> {
        let first = f
            .first()
            .and_then(|&v| self.field.inv(v))
            .ok_or(SeriesError::NonUnit)?;
        let mut g = buffer(f.len())?;
        g.resize(f.len().min(TRIANGULAR_LEAF), 0);
        g[0] = self.field.neg(1);
        let scale = self.field.neg(first);
        self.solve(&mut g, &f[1..], 0, |_, c| self.field.mul(c, scale))?;
        while g.len() < f.len() {
            let m = g.len();
            let n = m.checked_mul(2).ok_or(SeriesError::Overflow)?.min(f.len());
            // fg ≡ 1 mod x^m, so only the high half of fg and low half
            // of g((fg−1)/x^m) enter the Newton correction.
            let error = self.window(&f[..n], &g, m..n)?;
            let correction = self.window(&g, &error, 0..n - m)?;
            g.extend(correction.into_iter().map(|c| self.field.neg(c)));
        }
        Ok(g)
    }

    // Each slot starts with contributions from all solved blocks on its
    // left. Solve the left half, add its product to the right, and recurse.
    fn solve(
        &self,
        out: &mut [u64],
        weights: &[u64],
        start: usize,
        normalize: impl Fn(usize, u64) -> u64 + Copy,
    ) -> ModResult<()> {
        check_cancelled()?;
        let n = out.len();
        if n <= TRIANGULAR_LEAF {
            for i in 0..n {
                let value = normalize(start + i, out[i]);
                out[i] = value;
                self.field
                    .vec_fma_mod(&mut out[i + 1..], &weights[..n - 1 - i], value);
            }
            return Ok(());
        }
        let m = n.div_ceil(2);
        let (left, right) = out.split_at_mut(m);
        self.solve(left, weights, start, normalize)?;
        let update = self.window(left, &weights[..n - 1], m - 1..n - 1)?;
        self.field.vec_add_mod(right, &update);
        self.solve(right, weights, start + m, normalize)
    }

    fn window(&self, a: &[u64], b: &[u64], keep: Range<usize>) -> ModResult<Vec<u64>> {
        let a = &a[..keep.end.min(a.len())];
        let b = &b[..keep.end.min(b.len())];
        // A cyclic convolution is exact here if every wrapped coefficient
        // lands below keep.start. In particular a Newton high half needs
        // just N points, rather than a zero-padded 2N-point transform.
        let span = a
            .len()
            .checked_add(b.len())
            .ok_or(SeriesError::Overflow)?
            .saturating_sub(1)
            .saturating_sub(keep.start);
        let size = keep
            .end
            .max(span)
            .checked_next_power_of_two()
            .ok_or(SeriesError::Overflow)?;
        // A short final Newton step just above a power of two needs only
        // a few antidiagonals. Do not transform the entire prefix for them.
        if keep.start != 0 && keep.len() <= size.ilog2() as usize {
            let mut out = buffer(keep.len())?;
            for k in keep {
                out.push(super::product_coefficient(
                    a,
                    b,
                    k,
                    &FieldRing(&self.field),
                )?);
            }
            return Ok(out);
        }
        let mut values = if a.len().min(b.len()) >= NTT_MIN && size / 2 <= self.roots.len() {
            self.transform_product(a, b, size)?
        } else {
            karatsuba::product(a, b, keep.end, &FieldRing(&self.field), &|dst, x, y| {
                for (i, &c) in x.iter().enumerate() {
                    check_cancelled()?;
                    let width = y.len().min(dst.len() - i);
                    self.field
                        .vec_fma_mod(&mut dst[i..i + width], &y[..width], c);
                }
                Ok(())
            })?
        };
        values.copy_within(keep.clone(), 0);
        values.truncate(keep.len());
        Ok(values)
    }

    fn transform_product(&self, a: &[u64], b: &[u64], size: usize) -> ModResult<Vec<u64>> {
        let field = self.field;
        let forward = |slice: &[u64]| -> ModResult<Vec<u64>> {
            let mut values = buffer(size)?;
            values.extend_from_slice(slice);
            values.resize(size, 0);
            ntt_layers::<false>(&mut values, &self.roots, |x, y, w| {
                field.ntt_butterfly(x, y, w)
            })?;
            Ok(values)
        };
        let mut values = forward(a)?;
        let rhs = forward(b)?;
        for (x, y) in values.iter_mut().zip(rhs) {
            check_cancelled()?;
            *x = field.mul(*x, y);
        }
        ntt_layers::<true>(&mut values, &self.roots, |x, y, w| {
            field.ntt_butterfly_transpose(x, y, w)
        })?;
        // The transpose computes size times the cyclically reversed result.
        values[1..].reverse();
        let scale = field.inv(size as u64).ok_or(SeriesError::NonUnit)?;
        field.vec_mul_scalar_mod(&mut values, scale);
        Ok(values)
    }
}

const NTT_MIN: usize = 192;
const TRIANGULAR_LEAF: usize = 256;

// A nonsquare supplies the full two-power order without factoring p−1.
// Prefixes of this bit-reversed table serve every smaller transform.
fn twiddles(field: Zp64, count: usize) -> ModResult<Vec<u64>> {
    let p = field.characteristic();
    let mut generator = 2;
    while field.pow(generator, (p - 1) / 2) != p - 1 {
        check_cancelled()?;
        generator += 1;
    }
    let mut roots = buffer(count)?;
    roots.push(1);
    while roots.len() < count {
        let m = roots.len();
        let factor = field.pow(generator, (p - 1) >> (m.ilog2() + 2));
        for i in 0..m {
            check_cancelled()?;
            roots.push(field.mul(roots[i], factor));
        }
    }
    Ok(roots)
}

// Index zero is the identity: g(0) is prescribed, not integrated.
fn reciprocal_indices(field: Zp64, n: usize) -> ModResult<Vec<u64>> {
    if n as u64 > field.characteristic() {
        return Err(SeriesError::NonUnit);
    }
    let mut inv = buffer(n)?;
    inv.push(1);
    for i in 1..n {
        check_cancelled()?;
        inv.push(i as u64);
    }
    for chunk in inv[1..].chunks_mut(4096) {
        check_cancelled()?;
        field.batch_inv(chunk).ok_or(SeriesError::NonUnit)?;
    }
    Ok(inv)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::series::convolve;

    #[test]
    fn cyclic_high_half_uses_a_short_transform_without_wraparound() {
        let field = Zp64::new(998_244_353).unwrap();
        let plan = Products::new(field, 2048).unwrap();
        for size in [512, 1024, 2048] {
            let a = vec![field.characteristic() - 3; size];
            let b = vec![5; size / 2];
            let expected = convolve(&a, &b, size, &FieldRing(&field)).unwrap();
            let cyclic = plan.transform_product(&a, &b, size).unwrap();
            assert_ne!(cyclic[0], expected[0]);
            assert_eq!(cyclic[size / 2..], expected[size / 2..]);
            assert_eq!(
                plan.window(&a, &b, size / 2..size).unwrap(),
                expected[size / 2..]
            );
        }
        assert!(matches!(
            Products::new(field, usize::MAX),
            Err(SeriesError::Overflow)
        ));
    }
}
