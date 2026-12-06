//! Linearization and division-free determinant of Frobenius.

use num_bigint::BigInt;
use num_traits::One;
use symrs_algebra::linear::normal_forms::DenseMatrix;

use super::extension::{Element, UnramifiedRing};

pub(super) fn linear_frobenius(
    ring: &UnramifiedRing<'_>,
    semilinear: DenseMatrix<Element>,
    n: usize,
) -> DenseMatrix<Element> {
    if n == 1 {
        return semilinear;
    }
    let root = ring.frobenius_root();
    let size = semilinear.rows();
    let mut product = semilinear.clone();
    for _ in 1..n {
        // Column convention: compose (M σ) with the previous iterate.
        let twisted =
            DenseMatrix::from_fn(size, size, |i, j| ring.evaluate(&product[(i, j)], &root))
                .expect("Frobenius twist preserves the matrix shape");
        product = DenseMatrix::from_fn(size, size, |i, j| {
            dot(
                ring,
                (0..size).map(|k| (&semilinear[(i, k)], &twisted[(k, j)])),
            )
        })
        .expect("Frobenius product preserves the matrix shape");
    }
    product
}

pub(super) fn determinant_coefficients(
    ring: &UnramifiedRing<'_>,
    m: &DenseMatrix<Element>,
) -> Vec<Element> {
    // Division-free Berkowitz recursion. For a corner a, trailing block B,
    // row R and column C, multiply det(I−tB) by 1−ta−t²R(I−tB)^(-1)C,
    // truncated at the dimension of the block being reconstructed.
    let size = m.rows();
    let mut coefficients = vec![vec![BigInt::one()]];
    let negative_one = BigInt::from(-1);
    for first in (0..size).rev() {
        let tail = first + 1..size;
        let mut factor = vec![
            vec![BigInt::one()],
            ring.scale(&m[(first, first)], &negative_one),
        ];
        let mut column: Vec<_> = tail.clone().map(|j| m[(j, first)].clone()).collect();
        for k in 0..tail.len() {
            let entry = dot(ring, tail.clone().map(|j| &m[(first, j)]).zip(&column));
            factor.push(ring.scale(&entry, &negative_one));
            if k + 1 < tail.len() {
                column = tail
                    .clone()
                    .map(|i| dot(ring, tail.clone().map(|j| &m[(i, j)]).zip(&column)))
                    .collect();
            }
        }
        let mut next = vec![Vec::new(); factor.len()];
        for (i, a) in factor.iter().enumerate() {
            for (dest, b) in next[i..].iter_mut().zip(&coefficients) {
                ring.add_assign(dest, &ring.mul(a, b));
            }
        }
        coefficients = next;
    }
    coefficients
}

fn dot<'a>(
    ring: &UnramifiedRing<'_>,
    entries: impl Iterator<Item = (&'a Element, &'a Element)>,
) -> Element {
    entries.fold(Vec::new(), |mut sum, (a, b)| {
        ring.add_assign(&mut sum, &ring.mul(a, b));
        sum
    })
}
