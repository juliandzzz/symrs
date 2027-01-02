//! Full and low products over commutative rings, in ascending degree.

use symrs_core::{Cancelled, check_cancelled};

pub(crate) const LEAF: usize = 32;

pub(crate) trait Arithmetic<C> {
    type Error: From<Cancelled>;

    fn zeroes(&self, len: usize) -> Result<Vec<C>, Self::Error>;
    fn add(&self, a: &C, b: &C) -> Result<C, Self::Error>;
    fn sub(&self, a: &C, b: &C) -> Result<C, Self::Error>;
    /// Add the low coefficients of `a * b` into the existing output window.
    fn accumulate(&self, out: &mut [C], a: &[C], b: &[C]) -> Result<(), Self::Error>;
}

/// First `len` coefficients, retaining zero padding even for a zero product.
pub(crate) fn product<C: Clone, R: Arithmetic<C>>(
    a: &[C],
    b: &[C],
    len: usize,
    ring: &R,
) -> Result<Vec<C>, R::Error> {
    let mut out = ring.zeroes(len)?;
    add_product(&mut out, a, b, ring)?;
    Ok(out)
}

fn add_product<C: Clone, R: Arithmetic<C>>(
    out: &mut [C],
    a: &[C],
    b: &[C],
    ring: &R,
) -> Result<(), R::Error> {
    check_cancelled()?;
    let a = &a[..a.len().min(out.len())];
    let b = &b[..b.len().min(out.len())];
    if a.is_empty() || b.is_empty() {
        return Ok(());
    }
    let (a, b) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let len = out.len().min(a.len().saturating_add(b.len() - 1));
    let out = &mut out[..len];
    if b.len() <= LEAF {
        return ring.accumulate(out, b, a);
    }
    // Tile long quotients so the recursion stays balanced.
    let m = a.len().div_ceil(2);
    if m >= b.len() {
        for (i, chunk) in a.chunks(b.len()).enumerate() {
            add_product(&mut out[i * b.len()..], chunk, b, ring)?;
        }
        return Ok(());
    }
    let (a0, a1) = a.split_at(m);
    let (b0, b1) = b.split_at(m);
    // If the high-high term lies outside the window, compute just the
    // visible cross terms rather than forming and then cancelling it.
    if len - m <= m {
        add_product(out, a0, b0, ring)?;
        add_product(&mut out[m..], a0, b1, ring)?;
        return add_product(&mut out[m..], a1, b0, ring);
    }

    let shift = 2 * m;
    let lo = product(a0, b0, shift, ring)?;
    let hi = product(a1, b1, shift, ring)?;
    let sum_a = sum_halves(a0, a1, ring)?;
    let sum_b = sum_halves(b0, b1, ring)?;
    let mid = &mut out[m..];
    let len = mid.len().min(shift);
    add_product(&mut mid[..len], &sum_a, &sum_b, ring)?;
    for (dest, (low, high)) in mid.iter_mut().zip(lo.iter().zip(&hi)) {
        check_cancelled()?;
        *dest = ring.sub(dest, &ring.add(low, high)?)?;
    }
    for (dest, value) in out.iter_mut().zip(lo.into_iter().chain(hi)) {
        check_cancelled()?;
        *dest = ring.add(dest, &value)?;
    }
    Ok(())
}

fn sum_halves<C: Clone, R: Arithmetic<C>>(
    low: &[C],
    high: &[C],
    ring: &R,
) -> Result<Vec<C>, R::Error> {
    let mut sum = ring.zeroes(low.len())?;
    for (dest, (a, b)) in sum.iter_mut().zip(low.iter().zip(high)) {
        check_cancelled()?;
        *dest = ring.add(a, b)?;
    }
    sum[high.len()..].clone_from_slice(&low[high.len()..]);
    Ok(sum)
}
