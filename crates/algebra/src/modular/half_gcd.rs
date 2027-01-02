//! Divide-and-conquer Euclidean reduction over a prime field.
//! Coefficients are canonical residues, in increasing order; zero is empty.

use symrs_core::check_cancelled;

use super::{
    KernelResult, Zp64,
    ff_kernel::{self as ff, FieldPolynomial as Poly},
};
use crate::karatsuba;

type Pair = [Poly; 2];
type Matrix = [Pair; 2];
type Visit<'a> = dyn FnMut(&[u64], u64) + 'a;

const EUCLID_LEAF: usize = 96;

/// The unimodular Euclidean row transformation up to the first remainder of
/// degree below `ceil(max(deg(a), deg(b))/2)`. The larger input is placed first.
/// The rows multiply the original column `(a, b)`, without monic normalization.
pub fn half_gcd_matrix(field: Zp64, a: &[u64], b: &[u64]) -> KernelResult<[[Vec<u64>; 2]; 2]> {
    let (a, b) = (trimmed(a), trimmed(b));
    let target = a.len().max(b.len()) / 2;
    Ok(reduce(field, a, b, target, &mut |_, _| {})?.matrix)
}

/// Monic gcd; `gcd(0, 0) = 0`.
pub fn gcd(field: Zp64, a: &[u64], b: &[u64]) -> KernelResult<Poly> {
    check_cancelled()?;
    gcd_owned(field, trimmed(a).to_vec(), trimmed(b).to_vec())
}

pub(crate) fn gcd_owned(field: Zp64, mut a: Poly, mut b: Poly) -> KernelResult<Poly> {
    check_cancelled()?;
    ff::trim(&mut a);
    ff::trim(&mut b);
    if a.len().max(b.len()) <= EUCLID_LEAF {
        return Ok(ff::gcd_owned(field, a, b)?);
    }
    let mut d = finish(field, a, b, &mut |_, _| {})?;
    if let Some(&lead) = d.last() {
        scale(field, &mut d, field.inv(lead).unwrap());
    }
    Ok(d)
}

/// Returns `(d, s, t)` with monic `d = s*a + t*b`; all three are zero for `(0,0)`.
pub fn extended_gcd_half_gcd(
    field: Zp64,
    a: &[u64],
    b: &[u64],
) -> KernelResult<(Poly, Poly, Poly)> {
    let Reduction {
        pair: [mut d, _],
        matrix: [[mut s, mut t], _],
    } = reduce(field, trimmed(a), trimmed(b), 0, &mut |_, _| {})?;
    let Some(&lead) = d.last() else {
        return Ok((d, Vec::new(), Vec::new()));
    };
    let unit = field.inv(lead).unwrap();
    for p in [&mut d, &mut s, &mut t] {
        scale(field, p, unit);
    }
    Ok((d, s, t))
}

/// Sylvester resultant, preserving input order and leading coefficients.
pub fn resultant(field: Zp64, a: &[u64], b: &[u64]) -> KernelResult<u64> {
    check_cancelled()?;
    let (a, b) = (trimmed(a), trimmed(b));
    if a.is_empty() || b.is_empty() {
        return Ok(0);
    }
    let (mut value, mut degree) = (1, a.len().max(b.len()) - 1);
    if a.len() < b.len() && a.len().is_multiple_of(2) && b.len().is_multiple_of(2) {
        value = field.neg(value);
    }
    // Res(A,B) = (-1)^(ab) lc(B)^(a-c) Res(B,C). A truncated block
    // preserves the quotient and lc(B), but c is known only at the next visit.
    let mut pending = (1, degree);
    let d = finish(field, a.to_vec(), b.to_vec(), &mut |q, leading| {
        let next = degree - (q.len() - 1);
        value = field.mul(value, field.pow(pending.0, (pending.1 - next) as u64));
        if degree & next & 1 != 0 {
            value = field.neg(value);
        }
        pending = (leading, degree);
        degree = next;
    })?;
    Ok(if d.len() == 1 {
        field.mul(value, field.pow(pending.0, pending.1 as u64))
    } else {
        0
    })
}

/// Cauchy/Padé reconstruction from a residue `p` modulo `m`, with `deg p < deg m`.
/// Returns a reduced `(n, d)` with `n = p*d mod m`, `deg n < numerator_len`,
/// `deg d <= denominator_degree`, and `d` monic and invertible modulo `m`.
/// `numerator_len` must be positive and the sum of bounds at most `deg m` for uniqueness.
pub fn rational_reconstruction(
    field: Zp64,
    m: &[u64],
    p: &[u64],
    numerator_len: usize,
    denominator_degree: usize,
) -> KernelResult<Option<(Poly, Poly)>> {
    check_cancelled()?;
    let (m, p) = (trimmed(m), trimmed(p));
    if numerator_len == 0
        || p.len() >= m.len()
        || numerator_len.saturating_add(denominator_degree) >= m.len()
    {
        return Ok(None);
    }
    let Reduction {
        pair: [_, mut n],
        matrix: [_, [_, mut d]],
    } = reduce(field, m, p, numerator_len, &mut |_, _| {})?;
    // The second row is primitive by unimodularity. Any common divisor of
    // n and d must therefore divide m and would be a pole at a fit point.
    if d.len() > denominator_degree + 1 {
        return Ok(None);
    }
    if d.len() > 1 {
        let pole = if m[..m.len() - 1].iter().all(|&x| x == 0) {
            d[0] == 0 // Padé modulus: a power of x.
        } else {
            gcd(field, m, &d)? != [1]
        };
        if pole {
            return Ok(None);
        }
    }
    let unit = field.inv(*d.last().unwrap()).unwrap();
    scale(field, &mut n, unit);
    scale(field, &mut d, unit);
    Ok(Some((n, d)))
}

/// Traverse the exact quotient ladder without forming full-size Bézout rows.
pub(crate) fn visit_quotients(
    field: Zp64,
    a: &[u64],
    b: &[u64],
    mut visit: impl FnMut(&[u64]),
) -> KernelResult<()> {
    finish(field, a.to_vec(), b.to_vec(), &mut |q, _| visit(q))?;
    Ok(())
}

fn trimmed(mut p: &[u64]) -> &[u64] {
    while p.last() == Some(&0) {
        p = &p[..p.len() - 1];
    }
    p
}

fn scale(field: Zp64, p: &mut [u64], c: u64) {
    for a in p {
        *a = field.mul(*a, c);
    }
}

// For a gcd or resultant, reducing a quarter of the degree at a time
// skips composing two large matrices only to discard the transformation.
fn finish(field: Zp64, mut a: Poly, mut b: Poly, visit: &mut Visit<'_>) -> KernelResult<Poly> {
    check_cancelled()?;
    if a.len() < b.len() {
        std::mem::swap(&mut a, &mut b);
    }
    while !b.is_empty() {
        let target = a.len() - a.len() / 4;
        if a.len() > EUCLID_LEAF && b.len() > target {
            [a, b] = reduce(field, &a, &b, target, visit)?.pair;
            if b.is_empty() {
                break;
            }
        }
        let (q, r) = divide_remainder(field, a, &b)?;
        visit(&q, *b.last().unwrap());
        (a, b) = (b, r);
    }
    Ok(a)
}

struct Reduction {
    pair: Pair,
    matrix: Matrix,
}

// Return consecutive remainders with deg(second) < target <= deg(first).
// A degree jump may cross the target; never extrapolate a quotient past it.
fn reduce(
    field: Zp64,
    a: &[u64],
    b: &[u64],
    target: usize,
    visit: &mut Visit<'_>,
) -> KernelResult<Reduction> {
    check_cancelled()?;
    if a.len() < b.len() {
        let mut block = reduce(field, b, a, target, visit)?;
        for row in &mut block.matrix {
            row.swap(0, 1);
        }
        return Ok(block);
    }
    if b.len() <= target || a.len() <= EUCLID_LEAF {
        let mut block = Reduction {
            pair: [a.to_vec(), b.to_vec()],
            matrix: [[vec![1], vec![]], [vec![], vec![1]]],
        };
        while block.pair[1].len() > target {
            block.step(field, visit)?;
        }
        return Ok(block);
    }
    let degree = a.len() - 1;
    if target * 2 > a.len() {
        // Only the top 2*(degree-target)+1 coefficients determine this prefix.
        // Each matrix entry has degree <= degree-target, so restoring the low
        // coefficients cannot alter any pivot of degree >= target.
        let shift = 2 * target - degree;
        let mut block = reduce(field, &a[shift..], &b[shift..], target - shift, visit)?;
        for (row, value) in block.matrix.iter().zip(&mut block.pair) {
            let mut bottom = linear_combination(field, row, &a[..shift], &b[..shift])?;
            add_at(field, &mut bottom, shift, value);
            ff::trim(&mut bottom);
            *value = bottom;
        }
        return Ok(block);
    }
    let mid = (degree + target).div_ceil(2);
    let mut first = reduce(field, a, b, mid, visit)?;
    if first.pair[1].len() <= target {
        return Ok(first);
    }
    first.step(field, visit)?;
    if first.pair[1].len() <= target {
        return Ok(first);
    }
    let [c, d] = first.pair;
    let mut second = reduce(field, &c, &d, target, visit)?;
    let [[s, t], [u, v]] = first.matrix;
    for row in &mut second.matrix {
        *row = [
            linear_combination(field, row, &s, &u)?,
            linear_combination(field, row, &t, &v)?,
        ];
    }
    Ok(second)
}

impl Reduction {
    fn step(&mut self, field: Zp64, visit: &mut Visit<'_>) -> KernelResult<()> {
        let [a, b] = &mut self.pair;
        let (q, r) = divide_remainder(field, std::mem::take(a), b)?;
        visit(&q, *b.last().unwrap());
        *a = std::mem::replace(b, r);
        let [top, bottom] = &mut self.matrix;
        for (s, t) in top.iter_mut().zip(bottom) {
            let next = ff::subtract(field, s, &multiply(field, &q, t)?);
            *s = std::mem::replace(t, next);
        }
        Ok(())
    }
}

pub(crate) fn linear_combination(
    field: Zp64,
    row: &Pair,
    a: &[u64],
    b: &[u64],
) -> KernelResult<Poly> {
    let mut result = multiply(field, &row[0], a)?;
    add_at(field, &mut result, 0, &multiply(field, &row[1], b)?);
    ff::trim(&mut result);
    Ok(result)
}

fn add_at(field: Zp64, target: &mut Poly, offset: usize, p: &[u64]) {
    if p.is_empty() {
        return;
    }
    if target.len() < offset + p.len() {
        target.resize(offset + p.len(), 0);
    }
    for (x, &y) in target[offset..].iter_mut().zip(p) {
        *x = field.add(*x, y);
    }
}

pub(crate) fn multiply(field: Zp64, a: &[u64], b: &[u64]) -> KernelResult<Poly> {
    if a.is_empty() || b.is_empty() {
        return Ok(Vec::new());
    }
    let mut result = karatsuba::product(a, b, a.len() + b.len() - 1, &FieldProduct(field))?;
    ff::trim(&mut result);
    Ok(result)
}

struct FieldProduct(Zp64);

impl karatsuba::Arithmetic<u64> for FieldProduct {
    type Error = ff::KernelError;

    fn zeroes(&self, len: usize) -> KernelResult<Poly> {
        ff::zeroes(len)
    }

    fn add(&self, &a: &u64, &b: &u64) -> KernelResult<u64> {
        Ok(self.0.add(a, b))
    }

    fn sub(&self, &a: &u64, &b: &u64) -> KernelResult<u64> {
        Ok(self.0.sub(a, b))
    }

    fn accumulate(&self, out: &mut [u64], a: &[u64], b: &[u64]) -> KernelResult<()> {
        ff::accumulate(self.0, out, a, b)
    }
}

pub(super) fn low_product(field: Zp64, a: &[u64], b: &[u64], len: usize) -> KernelResult<Poly> {
    karatsuba::product(a, b, len, &FieldProduct(field))
}

// Newton doubling for both reversed polynomial division and epsilon replay.
pub(super) fn reciprocal(field: Zp64, divisor: &[u64], len: usize) -> KernelResult<Poly> {
    let constant = divisor
        .first()
        .and_then(|&v| field.inv(v))
        .ok_or(ff::KernelError::Invariant("non-unit power series"))?;
    let mut inverse = vec![constant];
    while inverse.len() < len {
        let known = inverse.len();
        let next = len.min(2 * known);
        let error = low_product(field, divisor, &inverse, next)?;
        let delta = low_product(field, &inverse, &error[known..], next - known)?;
        inverse.extend(delta.into_iter().map(|c| field.neg(c)));
    }
    Ok(inverse)
}

pub(crate) fn divide_remainder(field: Zp64, a: Poly, b: &[u64]) -> KernelResult<(Poly, Poly)> {
    let len = a.len().saturating_sub(b.len() - 1);
    if len.min(b.len()) <= EUCLID_LEAF {
        return ff::divide_remainder(field, a, b);
    }
    // Reverse division becomes a truncated series product.
    let reverse = |p: &[u64]| p.iter().rev().take(len).copied().collect::<Poly>();
    let inverse = reciprocal(field, &reverse(b), len)?;
    let mut q = low_product(field, &reverse(&a), &inverse, len)?;
    q.reverse();
    let product = low_product(field, &q, b, b.len() - 1)?;
    let r = ff::subtract(field, &a[..b.len() - 1], &product);
    Ok((q, r))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn dense(field: Zp64, degree: usize, mut seed: u64) -> Poly {
        let mut p: Poly = (0..=degree)
            .map(|_| field.normalize(ff::splitmix64(&mut seed)))
            .collect();
        if p[degree] == 0 {
            p[degree] = 1;
        }
        p
    }

    #[test]
    fn karatsuba_windows_match_schoolbook_across_splits_and_tiles() {
        for p in [97, 1_000_000_007, 18_446_744_073_709_551_557] {
            let field = Zp64::new(p).unwrap();
            for (n, m) in [(33, 33), (65, 34), (127, 93), (513, 65)] {
                let a = dense(field, n - 1, 21);
                let b = dense(field, m - 1, 53);
                let full = ff::multiply(field, &a, &b).unwrap();
                for len in [0, 32, 33, n, n + 1, n + 2, n + m - 1, n + m + 3] {
                    let mut expected = full.clone();
                    expected.resize(len, 0);
                    assert_eq!(
                        karatsuba::product(&b, &a, len, &FieldProduct(field)).unwrap(),
                        expected
                    );
                }
            }
        }
    }

    #[test]
    fn workspace_failures_and_cancellation_remain_distinct() {
        let field = Zp64::new(97).unwrap();
        let a = dense(field, 257, 17);
        let b = dense(field, 256, 42);
        assert_eq!(
            ff::zeroes::<u64>(usize::MAX / 2),
            Err(ff::KernelError::Allocation)
        );
        symrs_core::with_timeout(Duration::ZERO, || {
            assert_eq!(
                gcd(field, &a, &b),
                Err(ff::KernelError::Cancelled(symrs_core::Cancelled::timeout()))
            );
            assert_eq!(
                extended_gcd_half_gcd(field, &a, &b),
                Err(ff::KernelError::Cancelled(symrs_core::Cancelled::timeout()))
            );
        });
    }

    fn classical(field: Zp64, a: &[u64], b: &[u64], target: usize) -> Reduction {
        let mut matrix = [[vec![1], vec![]], [vec![], vec![1]]];
        let (mut a, mut b) = (trimmed(a).to_vec(), trimmed(b).to_vec());
        if a.len() < b.len() {
            std::mem::swap(&mut a, &mut b);
            matrix.swap(0, 1);
        }
        while b.len() > target {
            let (q, r) = ff::divide_remainder(field, a, &b).unwrap();
            let [top, bottom] = &mut matrix;
            for (s, t) in top.iter_mut().zip(bottom) {
                let next = ff::subtract(field, s, &ff::multiply(field, &q, t).unwrap());
                *s = std::mem::replace(t, next);
            }
            (a, b) = (b, r);
        }
        Reduction {
            pair: [a, b],
            matrix,
        }
    }

    fn classical_resultant(field: Zp64, a: &[u64], b: &[u64]) -> u64 {
        let (mut a, mut b) = (trimmed(a).to_vec(), trimmed(b).to_vec());
        if a.is_empty() || b.is_empty() {
            return 0;
        }
        let mut value = 1;
        while b.len() > 1 {
            let r = ff::remainder(field, a.clone(), &b).unwrap();
            if r.is_empty() {
                return 0;
            }
            if (a.len() - 1) & (b.len() - 1) & 1 != 0 {
                value = field.neg(value);
            }
            value = field.mul(
                value,
                field.pow(*b.last().unwrap(), (a.len() - r.len()) as u64),
            );
            (a, b) = (b, r);
        }
        field.mul(value, field.pow(b[0], (a.len() - 1) as u64))
    }

    #[test]
    fn exact_euclidean_prefixes_across_degree_jumps_and_prime_widths() {
        let wide = (1..).find_map(|k| Zp64::new((1 << 62) - k)).unwrap();
        for field in [
            Zp64::new(2).unwrap(),
            Zp64::new(101).unwrap(),
            wide,
            Zp64::new(18_446_744_073_709_551_557).unwrap(),
        ] {
            let a = dense(field, 301, 407);
            let b = dense(field, 282, 123);
            let common = dense(field, 119, 809);
            let ac = ff::multiply(field, &a, &common).unwrap();
            let bc = ff::multiply(field, &b, &common).unwrap();
            let mut gap = ac.clone();
            gap[6] = field.add(gap[6], 1);
            for (x, y) in [
                (&a[..], &b[..]),
                (&b, &a),
                (&ac, &bc),
                (&gap, &a),
                (&ac, &common),
                (&a, &a),
                (&a, &[]),
                (&[], &b),
                (&[], &[]),
                (&[1, 0, 0], &a),
                (&a, &[1]),
            ] {
                let degree = trimmed(x).len().max(trimmed(y).len()).saturating_sub(1);
                for target in [0, degree / 5, degree.div_ceil(2), degree * 4 / 5, degree] {
                    let actual =
                        reduce(field, trimmed(x), trimmed(y), target, &mut |_, _| {}).unwrap();
                    let reference = classical(field, x, y, target);
                    assert_eq!(actual.pair, reference.pair);
                    assert_eq!(actual.matrix, reference.matrix);
                    if target == degree.div_ceil(2) {
                        assert_eq!(half_gcd_matrix(field, x, y).unwrap(), reference.matrix);
                    }
                }
                let (d, s, t) = extended_gcd_half_gcd(field, x, y).unwrap();
                assert_eq!(d, ff::gcd(field, x, y).unwrap());
                assert_eq!(d, gcd(field, x, y).unwrap());
                assert_eq!(d, linear_combination(field, &[s, t], x, y).unwrap());
                assert_eq!(
                    resultant(field, x, y).unwrap(),
                    classical_resultant(field, x, y)
                );
            }
        }
    }

    #[test]
    fn pade_reconstruction_honors_both_bounds_and_rejects_nonunits() {
        let field = Zp64::new(1009).unwrap();
        let mut m = vec![0; 514];
        m[513] = 1;
        for len in [1, 97, 257, 413, 513] {
            let degree = 513 - len;
            let mut n = vec![0; len];
            n[len - 1] = 1;
            let mut d = dense(field, degree, 88);
            d[0] = 1;
            d[degree] = 1;
            let mut p = vec![0; 513];
            for i in 0..513 {
                let mut c = n.get(i).copied().unwrap_or(0);
                for j in 1..=degree.min(i) {
                    c = field.sub(c, field.mul(d[j], p[i - j]));
                }
                p[i] = c;
            }
            assert_eq!(
                rational_reconstruction(field, &m, &p, len, degree).unwrap(),
                Some((n, d))
            );
            if degree > 0 {
                assert_eq!(
                    rational_reconstruction(field, &m, &p, len, degree - 1).unwrap(),
                    None
                );
            }
            assert_eq!(
                rational_reconstruction(field, &m, &p, len - 1, degree).unwrap(),
                None
            );
        }
        assert_eq!(
            rational_reconstruction(field, &[0, 0, 1], &[0, 1], 1, 1).unwrap(),
            None
        );
        symrs_core::with_timeout(Duration::ZERO, || {
            assert!(extended_gcd_half_gcd(field, &m, &[1]).is_err());
            assert!(rational_reconstruction(field, &m, &[1], 1, 0).is_err());
        });
    }

    #[test]
    fn bounded_pade_recovers_exact_rational_up_to_order_4096() {
        let field = crate::modular::large_prime_fields(1).next().unwrap();
        for order in [256, 1024, 4096] {
            let mut m = vec![0; order + 1];
            m[order] = 1;
            let p = dense(field, order - 1, 932);
            let limit = order / 2;
            let (n, d) = rational_reconstruction(field, &m, &p, limit, limit)
                .unwrap()
                .unwrap();
            assert_eq!(n.len(), limit);
            assert_eq!(d.len(), limit + 1);
            assert_eq!(d.last(), Some(&1));
            assert_ne!(d[0], 0);
            let mut recovered = multiply(field, &p, &d).unwrap();
            recovered.truncate(order);
            ff::trim(&mut recovered);
            assert_eq!(n, recovered);
        }
    }

    #[test]
    fn dense_extended_gcd_matches_classical_up_to_degree_4096() {
        let field = crate::modular::large_prime_fields(1).next().unwrap();
        for degree in [256, 1024, 4096] {
            let a = dense(field, degree, 123);
            let b = dense(field, degree - 1, 456);
            let fast = extended_gcd_half_gcd(field, &a, &b).unwrap();
            let reference = classical(field, &a, &b, 0);
            let [mut d, _] = reference.pair;
            let [[mut s, mut t], _] = reference.matrix;
            let unit = field.inv(*d.last().unwrap()).unwrap();
            for p in [&mut d, &mut s, &mut t] {
                scale(field, p, unit);
            }
            assert_eq!(fast, (d, s, t));
        }
    }
}
