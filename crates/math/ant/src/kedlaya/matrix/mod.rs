//! Linearize semilinear Frobenius by composing its twists.

use symrs_algebra::linear::normal_forms::DenseMatrix;
use symrs_core::check_cancelled;

use super::extension::{Element, UnramifiedRing};
use crate::Result;

pub(super) fn linear_frobenius(
    ring: &UnramifiedRing<'_>,
    semilinear: DenseMatrix<Element>,
    n: usize,
) -> Result<DenseMatrix<Element>> {
    if n == 1 {
        return Ok(semilinear);
    }
    let root = ring.frobenius_root()?;
    let size = semilinear.rows();
    let mut product = semilinear.clone();
    for _ in 1..n {
        check_cancelled()?;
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
    Ok(product)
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
