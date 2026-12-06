//! Integral matrix actions on the Manin presentation and Farey edges.

use num_bigint::BigInt;
use num_integer::Integer;
use num_traits::{One, Signed, Zero};

pub(super) const S: [i64; 4] = [0, -1, 1, 0];
pub(super) const R: [i64; 4] = [0, -1, 1, -1];
pub(super) const R2: [i64; 4] = [-1, 1, -1, 0];
pub(super) const TRANSLATION: [i64; 4] = [1, 1, 0, 1];
pub(super) const REFLECTION: [i64; 4] = [-1, 0, 0, 1];

pub(super) struct Matrix([BigInt; 4]);

impl Matrix {
    pub(super) fn new<T: Into<BigInt>>(entries: [T; 4]) -> Self {
        Self(entries.map(Into::into))
    }

    pub(super) fn right_row<T: Into<BigInt>>(&self, [x, y]: [T; 2]) -> [BigInt; 2] {
        let (x, y) = (x.into(), y.into());
        let [a, b, c, d] = &self.0;
        [&x * a + &y * c, x * b + y * d]
    }

    pub(super) fn multiply(&self, rhs: &Self) -> Self {
        let [a, b, c, d] = &self.0;
        let [a, b] = rhs.right_row([a.clone(), b.clone()]);
        let [c, d] = rhs.right_row([c.clone(), d.clone()]);
        Self([a, b, c, d])
    }

    pub(super) fn adjugate(&self) -> Self {
        let [a, b, c, d] = &self.0;
        Self([d.clone(), -b, -c, a.clone()])
    }

    pub(super) fn bottom_row(&self) -> [BigInt; 2] {
        [self.0[2].clone(), self.0[3].clone()]
    }

    pub(super) fn symmetric_power(&self, degree: usize) -> Vec<Vec<BigInt>> {
        let [a, b, c, d] = &self.0;
        (0..=degree)
            .map(|x_power| {
                let mut polynomial = vec![BigInt::one()];
                for (x, y) in std::iter::repeat_n((a, c), x_power)
                    .chain(std::iter::repeat_n((b, d), degree - x_power))
                {
                    polynomial.push(BigInt::zero());
                    for k in (1..polynomial.len()).rev() {
                        polynomial[k] = &polynomial[k] * y + &polynomial[k - 1] * x;
                    }
                    polynomial[0] *= y;
                }
                polynomial
            })
            .collect()
    }

    pub(super) fn farey_edges(&self) -> impl Iterator<Item = Self> {
        let [a, b, c, d] = &self.0;
        let reverse = Self::new(S);
        from_infinity(a, c).chain(from_infinity(b, d).map(move |edge| edge.multiply(&reverse)))
    }
}

// Continued-fraction convergents give consecutive unimodular edges from ∞.
fn from_infinity(numerator: &BigInt, denominator: &BigInt) -> impl Iterator<Item = Matrix> {
    let (mut n, mut d) = if denominator.is_negative() {
        (-numerator, -denominator)
    } else {
        (numerator.clone(), denominator.clone())
    };
    let (mut p0, mut q0) = (BigInt::zero(), BigInt::one());
    let (mut p1, mut q1) = (BigInt::one(), BigInt::zero());
    std::iter::from_fn(move || {
        if d.is_zero() {
            return None;
        }
        let (quotient, remainder) = n.div_mod_floor(&d);
        n = std::mem::replace(&mut d, remainder);
        let p2 = &quotient * &p1 + &p0;
        let q2 = &quotient * &q1 + &q0;
        let (a, c) = if &p2 * &q1 - &p1 * &q2 == BigInt::one() {
            (p2.clone(), q2.clone())
        } else {
            (-&p2, -&q2)
        };
        let edge = Matrix([a, p1.clone(), c, q1.clone()]);
        p0 = std::mem::replace(&mut p1, p2);
        q0 = std::mem::replace(&mut q1, q2);
        Some(edge)
    })
}
