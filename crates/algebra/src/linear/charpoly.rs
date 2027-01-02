//! Division-free characteristic coefficients and adjugates over commutative rings.
//! No pivot, factorial, or trace coefficient needs to be invertible.

use std::collections::BTreeMap;

use super::fraction_free::RingContext;
use super::normal_forms::DenseMatrix;
use super::{CancelOnly, FieldError, WorkMeter, checkpoint};

/// The determinant followed by the classical adjugate (transposed cofactor matrix).
pub type DeterminantAndAdjugate<T> = (T, DenseMatrix<T>);

/// Coefficients of `det(λ I - A)` in descending degree order, including
/// the leading one. A nonsquare input returns `None`.
pub fn characteristic_polynomial_with<T: Clone, R: RingContext<T>>(
    ring: &R,
    a: &DenseMatrix<T>,
) -> Result<Option<Vec<T>>, FieldError<R::Error>> {
    characteristic_polynomial_metered(ring, a, &mut CancelOnly)
}

/// Like [`characteristic_polynomial_with`], charging for matrix scans,
/// Krylov products and truncated coefficient products.
///
/// # Errors
/// Returns cancellation or a failed ring operation, including zero tests.
pub fn characteristic_polynomial_metered<T: Clone, R: RingContext<T>>(
    ring: &R,
    a: &DenseMatrix<T>,
    meter: &mut impl WorkMeter,
) -> Result<Option<Vec<T>>, FieldError<R::Error>> {
    let Some(matrix) = IndexedMatrix::new(ring, a, meter)? else {
        return Ok(None);
    };
    matrix.berkowitz(ring, meter).map(Some)
}

/// Like [`characteristic_polynomial_metered`], borrowing sparse rows instead
/// of allocating a dense matrix. Returns `None` if a column index lies
/// outside the square matrix of order `rows.len()`.
pub fn characteristic_polynomial_sparse_metered<T: Clone, R: RingContext<T>>(
    ring: &R,
    rows: &[BTreeMap<usize, T>],
    meter: &mut impl WorkMeter,
) -> Result<Option<Vec<T>>, FieldError<R::Error>> {
    let entries = rows
        .iter()
        .map(|row| row.iter().map(|(&j, value)| (j, value)));
    let Some(matrix) = IndexedMatrix::index(ring, entries, meter)? else {
        return Ok(None);
    };
    matrix.berkowitz(ring, meter).map(Some)
}

/// Compute `det(A)` and `adj(A)` without division, even for singular matrices.
/// A nonsquare input returns `None`. The empty determinant is one.
pub fn determinant_and_adjugate_with<T: Clone, R: RingContext<T>>(
    ring: &R,
    a: &DenseMatrix<T>,
) -> Result<Option<DeterminantAndAdjugate<T>>, FieldError<R::Error>> {
    determinant_and_adjugate_metered(ring, a, &mut CancelOnly)
}

/// Like [`determinant_and_adjugate_with`], also metering the matrix polynomial.
///
/// # Errors
/// Returns cancellation, a failed ring operation or an invalid matrix shape.
pub fn determinant_and_adjugate_metered<T: Clone, R: RingContext<T>>(
    ring: &R,
    a: &DenseMatrix<T>,
    meter: &mut impl WorkMeter,
) -> Result<Option<DeterminantAndAdjugate<T>>, FieldError<R::Error>> {
    let Some(matrix) = IndexedMatrix::new(ring, a, meter)? else {
        return Ok(None);
    };
    let mut coefficients = matrix.berkowitz(ring, meter)?;
    let constant = coefficients.pop().expect("monic polynomial");
    let determinant = if a.rows().is_multiple_of(2) {
        constant
    } else {
        ring.neg(&constant).map_err(FieldError::Arithmetic)?
    };
    let adjugate = matrix.adjugate(ring, &coefficients, meter)?;
    Ok(Some((determinant, adjugate)))
}

// Index nonzeros once: all trailing Krylov products and the adjugate use
// the same rows. Coefficients themselves can be large, so borrow the matrix.
struct IndexedMatrix<'a, T> {
    rows: Vec<Vec<(usize, &'a T)>>,
}

impl<'a, T: Clone> IndexedMatrix<'a, T> {
    fn new<R: RingContext<T>>(
        ring: &R,
        a: &'a DenseMatrix<T>,
        meter: &mut impl WorkMeter,
    ) -> Result<Option<Self>, FieldError<R::Error>> {
        checkpoint(meter, 1)?;
        if a.rows() != a.cols() {
            return Ok(None);
        }
        let rows = (0..a.rows()).map(|i| (0..a.cols()).map(move |j| (j, &a[(i, j)])));
        Self::index(ring, rows, meter)
    }

    // Both representations yield columns in strictly increasing order.
    fn index<R: RingContext<T>>(
        ring: &R,
        entries: impl ExactSizeIterator<Item = impl Iterator<Item = (usize, &'a T)>>,
        meter: &mut impl WorkMeter,
    ) -> Result<Option<Self>, FieldError<R::Error>> {
        let n = entries.len();
        checkpoint(meter, n)?;
        let mut rows = Vec::with_capacity(n);
        for row in entries {
            let mut nonzeros = Vec::new();
            for (j, value) in row {
                checkpoint(meter, 1)?;
                if j >= n {
                    return Ok(None);
                }
                if !ring.try_is_zero(value).map_err(FieldError::Arithmetic)? {
                    nonzeros.push((j, value));
                }
            }
            rows.push(nonzeros);
        }
        Ok(Some(Self { rows }))
    }

    fn get(&self, row: usize, column: usize) -> Option<&T> {
        let entries = &self.rows[row];
        let index = entries.binary_search_by_key(&column, |&(j, _)| j).ok()?;
        Some(entries[index].1)
    }

    fn berkowitz<R: RingContext<T>>(
        &self,
        ring: &R,
        meter: &mut impl WorkMeter,
    ) -> Result<Vec<T>, FieldError<R::Error>> {
        let n = self.rows.len();
        let mut coefficients = vec![ring.one()];
        for first in (0..n).rev() {
            // For [a R; C B], multiply det(I-tB) by the truncated series
            // 1 - a t - sum_k (R B^k C) t^(k+2), without materializing powers.
            checkpoint(meter, coefficients.len())?;
            let mut next = Vec::with_capacity(coefficients.len() + 1);
            next.extend_from_slice(&coefficients);
            next.push(ring.zero());
            if let Some(diagonal) = self.get(first, first) {
                subtract_multiple(ring, &mut next[1..], diagonal, &coefficients, meter)?;
            }
            let start = first + 1;
            if self.rows[first].last().is_some_and(|&(j, _)| j >= start) {
                let mut column = Vec::with_capacity(n - start);
                for row in start..n {
                    checkpoint(meter, 1)?;
                    column.push(self.get(row, first).cloned().unwrap_or_else(|| ring.zero()));
                }
                for shift in 2..next.len() {
                    if vanishes(ring, &column, meter)? {
                        break;
                    }
                    let moment = self.dot(ring, first, &column, meter)?;
                    subtract_multiple(ring, &mut next[shift..], &moment, &coefficients, meter)?;
                    if shift + 1 < next.len() {
                        column = self.multiply_tail(ring, &column, meter)?;
                    }
                }
            }
            coefficients = next;
        }
        Ok(coefficients)
    }

    fn adjugate<R: RingContext<T>>(
        &self,
        ring: &R,
        coefficients: &[T],
        meter: &mut impl WorkMeter,
    ) -> Result<DenseMatrix<T>, FieldError<R::Error>> {
        // adj(A) = (-1)^(n-1) (A^(n-1) + c_1 A^(n-2) + ... + c_(n-1) I).
        // Evaluate one column at a time, keeping only one vector of powers.
        let n = self.rows.len();
        checkpoint(meter, n * n)?;
        let mut result = DenseMatrix::from_fn(n, n, |_, _| ring.zero())?;
        for j in 0..n {
            checkpoint(meter, n)?;
            let mut column = vec![ring.zero(); n];
            column[j] = ring.one();
            for c in &coefficients[1..] {
                column = self.multiply_tail(ring, &column, meter)?;
                column[j] = ring.add(&column[j], c).map_err(FieldError::Arithmetic)?;
            }
            for (i, value) in column.into_iter().enumerate() {
                checkpoint(meter, 1)?;
                result[(i, j)] = if n.is_multiple_of(2) {
                    ring.neg(&value).map_err(FieldError::Arithmetic)?
                } else {
                    value
                };
            }
        }
        Ok(result)
    }

    fn multiply_tail<R: RingContext<T>>(
        &self,
        ring: &R,
        column: &[T],
        meter: &mut impl WorkMeter,
    ) -> Result<Vec<T>, FieldError<R::Error>> {
        let n = self.rows.len();
        (n - column.len()..n)
            .map(|row| self.dot(ring, row, column, meter))
            .collect()
    }

    fn dot<R: RingContext<T>>(
        &self,
        ring: &R,
        row: usize,
        column: &[T],
        meter: &mut impl WorkMeter,
    ) -> Result<T, FieldError<R::Error>> {
        checkpoint(meter, 1)?;
        let start = self.rows.len() - column.len();
        let entries = &self.rows[row];
        let mut sum = ring.zero();
        for &(j, value) in &entries[entries.partition_point(|&(j, _)| j < start)..] {
            checkpoint(meter, 1)?;
            let x = &column[j - start];
            if ring.try_is_zero(x).map_err(FieldError::Arithmetic)? {
                continue;
            }
            let product = ring.mul(value, x).map_err(FieldError::Arithmetic)?;
            sum = ring.add(&sum, &product).map_err(FieldError::Arithmetic)?;
        }
        Ok(sum)
    }
}

fn subtract_multiple<T, R: RingContext<T>>(
    ring: &R,
    target: &mut [T],
    factor: &T,
    coefficients: &[T],
    meter: &mut impl WorkMeter,
) -> Result<(), FieldError<R::Error>> {
    checkpoint(meter, 1)?;
    if ring.try_is_zero(factor).map_err(FieldError::Arithmetic)? {
        return Ok(());
    }
    for (out, c) in target.iter_mut().zip(coefficients) {
        checkpoint(meter, 1)?;
        if ring.try_is_zero(c).map_err(FieldError::Arithmetic)? {
            continue;
        }
        let product = ring.mul(factor, c).map_err(FieldError::Arithmetic)?;
        *out = ring.sub(out, &product).map_err(FieldError::Arithmetic)?;
    }
    Ok(())
}

fn vanishes<T, R: RingContext<T>>(
    ring: &R,
    values: &[T],
    meter: &mut impl WorkMeter,
) -> Result<bool, FieldError<R::Error>> {
    for x in values {
        checkpoint(meter, 1)?;
        if !ring.try_is_zero(x).map_err(FieldError::Arithmetic)? {
            return Ok(false);
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linear::fraction_free::{CanonicalRing, determinant};
    use num_bigint::BigInt;
    use num_traits::{One, Zero};
    use symrs_core::{CancellationToken, Cancelled, with_cancellation};

    #[test]
    fn berkowitz_agrees_with_bareiss_at_enough_points_to_identify_the_polynomial() {
        for n in 1..=8 {
            let a = DenseMatrix::from_fn(n, n, |i, j| {
                BigInt::from((i * i + 3 * i * j + 7 * j + 5) % 13) - BigInt::from(6)
            })
            .unwrap();
            let coefficients = characteristic_polynomial_with(&CanonicalRing, &a)
                .unwrap()
                .unwrap();
            assert_eq!(coefficients.len(), n + 1);
            assert_eq!(coefficients[0], BigInt::one());
            for k in 0..=n {
                let lambda = BigInt::from(k) - BigInt::from(n / 2);
                let shifted = DenseMatrix::from_fn(n, n, |i, j| {
                    if i == j {
                        &lambda - &a[(i, j)]
                    } else {
                        -&a[(i, j)]
                    }
                })
                .unwrap();
                let value = coefficients
                    .iter()
                    .fold(BigInt::zero(), |sum, c| sum * &lambda + c);
                assert_eq!(determinant(&CanonicalRing, &shifted).unwrap(), Some(value));
            }
            let (det, adj) = determinant_and_adjugate_with(&CanonicalRing, &a)
                .unwrap()
                .unwrap();
            let diagonal =
                DenseMatrix::from_fn(
                    n,
                    n,
                    |i, j| if i == j { det.clone() } else { BigInt::zero() },
                )
                .unwrap();
            assert_eq!(a.multiply(&adj).unwrap(), diagonal);
            assert_eq!(adj.multiply(&a).unwrap(), diagonal);
            assert_eq!(determinant(&CanonicalRing, &a).unwrap(), Some(det));
        }
    }

    #[test]
    fn singular_adjugate_is_the_transposed_cofactor_matrix_not_an_inverse() {
        let a = DenseMatrix::new(2, 2, [2, 3, 4, 6].map(BigInt::from).to_vec()).unwrap();
        let (det, adj) = determinant_and_adjugate_with(&CanonicalRing, &a)
            .unwrap()
            .unwrap();
        assert!(det.is_zero());
        assert_eq!(adj.as_slice(), [6, -3, -4, 2].map(BigInt::from));
        let zero = DenseMatrix::new(1, 1, vec![BigInt::zero()]).unwrap();
        let (_, adj) = determinant_and_adjugate_with(&CanonicalRing, &zero)
            .unwrap()
            .unwrap();
        assert_eq!(adj.as_slice(), [BigInt::one()]);
    }

    #[test]
    fn empty_and_nonsquare_inputs_follow_the_determinant_convention() {
        let empty = DenseMatrix::<BigInt>::new(0, 0, vec![]).unwrap();
        assert_eq!(
            characteristic_polynomial_with(&CanonicalRing, &empty).unwrap(),
            Some(vec![BigInt::one()])
        );
        assert_eq!(
            determinant_and_adjugate_with(&CanonicalRing, &empty).unwrap(),
            Some((BigInt::one(), empty))
        );
        let different = DenseMatrix::<BigInt>::new(usize::MAX, 0, vec![]).unwrap();
        assert_eq!(
            characteristic_polynomial_with(&CanonicalRing, &different).unwrap(),
            None
        );
        assert_eq!(
            determinant_and_adjugate_with(&CanonicalRing, &different).unwrap(),
            None
        );
    }

    // Runtime residue ring, deliberately without exact division. Rejecting
    // zero products turns the sparse fast path into an observable contract.
    struct Residues(i32);

    impl RingContext<i32> for Residues {
        type Error = &'static str;
        fn zero(&self) -> i32 {
            0
        }
        fn one(&self) -> i32 {
            1
        }
        fn try_is_zero(&self, x: &i32) -> Result<bool, Self::Error> {
            if !(0..self.0).contains(x) {
                return Err("invalid residue");
            }
            Ok(*x == 0)
        }
        fn add(&self, x: &i32, y: &i32) -> Result<i32, Self::Error> {
            Ok((x + y).rem_euclid(self.0))
        }
        fn sub(&self, x: &i32, y: &i32) -> Result<i32, Self::Error> {
            Ok((x - y).rem_euclid(self.0))
        }
        fn mul(&self, x: &i32, y: &i32) -> Result<i32, Self::Error> {
            if *x == 0 || *y == 0 {
                return Err("redundant product");
            }
            Ok((x * y).rem_euclid(self.0))
        }
    }

    #[test]
    fn contextual_ring_handles_zero_divisors_and_propagates_failed_probes() {
        let a = DenseMatrix::new(3, 3, vec![2, 1, 0, 0, 3, 1, 4, 0, 2]).unwrap();
        for modulus in [6, 8, 11] {
            let ring = Residues(modulus);
            let coefficients = characteristic_polynomial_with(&ring, &a).unwrap().unwrap();
            assert_eq!(
                coefficients,
                [1_i32, -7, 16, -16].map(|x| x.rem_euclid(modulus))
            );
            let (det, adj) = determinant_and_adjugate_with(&ring, &a).unwrap().unwrap();
            assert_eq!(det, 16 % modulus);
            for i in 0..3 {
                for j in 0..3 {
                    let entry = (0..3).map(|k| a[(i, k)] * adj[(k, j)]).sum::<i32>();
                    assert_eq!(entry % modulus, if i == j { det } else { 0 });
                }
            }
        }
        let invalid = DenseMatrix::new(2, 2, vec![0, 0, 6, 0]).unwrap();
        assert_eq!(
            characteristic_polynomial_with(&Residues(6), &invalid),
            Err(FieldError::Arithmetic("invalid residue"))
        );
    }

    #[test]
    fn sparse_rows_match_dense_and_reject_out_of_range_columns() {
        let ring = Residues(7);
        let mut rows = [
            BTreeMap::from([(0, 3), (2, 5)]),
            BTreeMap::from([(0, 4), (1, 0)]),
            BTreeMap::from([(1, 2)]),
        ];
        let dense =
            DenseMatrix::from_fn(3, 3, |i, j| rows[i].get(&j).copied().unwrap_or(0)).unwrap();
        assert_eq!(
            characteristic_polynomial_sparse_metered(&ring, &rows, &mut CancelOnly),
            characteristic_polynomial_with(&ring, &dense)
        );
        rows[1].insert(3, 1);
        assert_eq!(
            characteristic_polynomial_sparse_metered(&ring, &rows, &mut CancelOnly),
            Ok(None)
        );
    }

    #[test]
    fn large_sparse_cycle_retains_the_last_krylov_moment() {
        let n = 96;
        let cycle = DenseMatrix::from_fn(n, n, |i, j| i32::from(j == (i + 1) % n)).unwrap();
        let mut work = 0usize;
        let coefficients =
            characteristic_polynomial_metered(&Residues(6), &cycle, &mut |units: usize| {
                work += units;
                Ok(())
            })
            .unwrap()
            .unwrap();
        assert_eq!(coefficients[0], 1);
        assert!(coefficients[1..n].iter().all(|&x| x == 0));
        assert_eq!(coefficients[n], 5);
        assert!(
            (n * n..12 * n * n).contains(&work),
            "unexpected work: {work}"
        );
    }

    #[test]
    fn cancellation_covers_entry_inner_products_and_adjugate_evaluation() {
        let token = CancellationToken::new();
        token.cancel();
        let a = DenseMatrix::from_fn(8, 8, |i, j| i32::from(i != j)).unwrap();
        let ring = Residues(6);
        let result = with_cancellation(&token, || characteristic_polynomial_with(&ring, &a));
        assert_eq!(result, Err(FieldError::Cancelled(Cancelled::requested())));
        let mut work = 0usize;
        characteristic_polynomial_metered(&ring, &a, &mut |units: usize| {
            work += units;
            Ok(())
        })
        .unwrap()
        .unwrap();
        let budget = |mut remaining: usize| {
            move |units: usize| {
                remaining = remaining
                    .checked_sub(units)
                    .ok_or_else(Cancelled::timeout)?;
                Ok(())
            }
        };
        let cancelled = FieldError::Cancelled(Cancelled::timeout());
        assert_eq!(
            characteristic_polynomial_metered(&ring, &a, &mut budget(work / 2)).unwrap_err(),
            cancelled
        );
        assert_eq!(
            determinant_and_adjugate_metered(&ring, &a, &mut budget(work + 100)).unwrap_err(),
            cancelled
        );
    }
}
