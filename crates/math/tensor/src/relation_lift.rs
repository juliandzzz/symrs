//! Certified lifts of descending tensor relation blocks.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::One;
use symrs::math::SmallInt;
use symrs::math::linear::sparse_zp64::SparseMatrixZp64;
use symrs::math::modular::{Zp64, crt_bigint, large_primes, reconstruct_rational};
use symrs::{Cancelled, check_cancelled};

pub(super) type IntegerRow = BTreeMap<usize, SmallInt>;

pub(super) fn integral_row<K>(
    row: BTreeMap<K, BigRational>,
    column: impl Fn(K) -> usize,
) -> Result<IntegerRow, Cancelled> {
    let mut denominator = BigInt::one();
    for value in row.values() {
        check_cancelled()?;
        if !value.denom().is_one() {
            denominator = symrs::math::integer_lcm(&denominator, value.denom());
        }
    }
    let mut result = IntegerRow::new();
    for (key, value) in row {
        check_cancelled()?;
        let (mut n, d) = value.into_raw();
        if d != denominator {
            n *= &denominator / d;
        }
        result.insert(column(key), n.into());
    }
    Ok(result)
}

/// Rows arrive shortest first. Give the Schur kernel one short reducer for
/// each distinct leading column, leaving collisions in the bottom block.
pub(super) fn certified_pivots(
    rows: &mut [IntegerRow],
    width: usize,
) -> Result<Option<Vec<IntegerRow>>, Cancelled> {
    check_cancelled()?;
    let mut seen = vec![false; width];
    let mut top = 0;
    for i in 0..rows.len() {
        check_cancelled()?;
        if let Some((&col, _)) = rows[i].last_key_value()
            && !std::mem::replace(&mut seen[col], true)
        {
            rows.swap(i, top);
            top += 1;
        }
    }

    let mut images = Vec::new();
    for prime in large_primes(usize::MAX) {
        check_cancelled()?;
        let field = Zp64::new(prime).expect("prime from algebra pool");
        // The algebra kernel leads from the left; tensor columns lead from the right.
        let entries = rows.iter().enumerate().flat_map(|(i, row)| {
            row.iter()
                .rev()
                .map(move |(&col, value)| (i, width - 1 - col, value.reduce_zp64(field)))
        });
        let Some(matrix) = SparseMatrixZp64::try_from_triplets(field, rows.len(), width, entries)?
        else {
            return Ok(None);
        };
        let Some(image) = matrix.try_structured_rref(top, true)? else {
            return Ok(None);
        };
        images.push((BigInt::from(prime), image));
        // Double the available height between Wang attempts. A changed
        // pivot or support profile means an unlucky image, not a zero entry.
        if images.len() < 2 || !images.len().is_power_of_two() {
            continue;
        }
        if !same_support(&images)? {
            return Ok(None);
        }
        if let Some(pivots) = reconstruct(&images, width)? {
            return Ok(certifies(rows, &pivots)?.then_some(pivots));
        }
    }
    Ok(None)
}

type Image = (BigInt, SparseMatrixZp64);

fn same_support(images: &[Image]) -> Result<bool, Cancelled> {
    let first = &images[0].1;
    for i in 0..first.shape().0 {
        check_cancelled()?;
        let row = first.row(i).expect("in bounds");
        for (_, matrix) in &images[1..] {
            let other = matrix.row(i).expect("same shape");
            if row.len() != other.len() || row.iter().zip(other).any(|(a, b)| a.0 != b.0) {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

fn reconstruct(images: &[Image], width: usize) -> Result<Option<Vec<IntegerRow>>, Cancelled> {
    let mut cache = BTreeMap::new();
    let mut residues = Vec::with_capacity(images.len());
    let mut pivots = Vec::new();
    let first = &images[0].1;
    for i in 0..first.shape().0 {
        check_cancelled()?;
        let row = first.row(i).expect("in bounds");
        let Some((&(head, _), tail)) = row.split_first() else {
            break;
        };
        let mut lifted = BTreeMap::from([(width - 1 - head, BigRational::one())]);
        for (j, &(col, _)) in tail.iter().enumerate() {
            check_cancelled()?;
            residues.clear();
            residues.extend(
                images
                    .iter()
                    .map(|(_, m)| m.row(i).expect("same support")[j + 1].1),
            );
            let value = if let Some(q) = cache.get(&residues) {
                q
            } else {
                let pairs: Vec<_> = residues
                    .iter()
                    .zip(images)
                    .map(|(&a, (p, _))| (BigInt::from(a), p.clone()))
                    .collect();
                let value = crt_bigint(&pairs).and_then(|(a, m)| reconstruct_rational(&a, &m));
                check_cancelled()?;
                let Some(value) = value else { return Ok(None) };
                cache.entry(residues.clone()).or_insert(value)
            };
            lifted.insert(width - 1 - col, value.clone());
        }
        pivots.push(integral_row(lifted, |id| id)?);
    }
    Ok(Some(pivots))
}

// For monic R with pivot columns P, check A = A[:,P] R exactly. This
// proves row(A) ⊆ row(R). Since rank_Q(A) ≥ rank_p(A) = #rows(R),
// equality follows: even a spurious extra identity cannot be accepted.
fn certifies(rows: &[IntegerRow], pivots: &[IntegerRow]) -> Result<bool, Cancelled> {
    let mut by_head = BTreeMap::new();
    for pivot in pivots {
        check_cancelled()?;
        let (&head, denominator) = pivot.last_key_value().expect("nonzero pivot");
        by_head.insert(head, (denominator, pivot));
    }
    for row in rows {
        check_cancelled()?;
        let mut common = SmallInt::from(1);
        for col in row.keys() {
            check_cancelled()?;
            if let Some(&(denominator, _)) = by_head.get(col)
                && !denominator.is_one()
            {
                common = common
                    .div_exact(&common.gcd(denominator))
                    .expect("gcd divides")
                    .mul(denominator);
            }
        }
        let mut residual = IntegerRow::new();
        for (&col, value) in row {
            check_cancelled()?;
            if let Some(&(denominator, pivot)) = by_head.get(&col) {
                let scale = common
                    .div_exact(denominator)
                    .expect("common multiple")
                    .mul(value);
                for (&free, coefficient) in pivot.range(..col) {
                    check_cancelled()?;
                    let slot = residual.entry(free).or_insert_with(|| SmallInt::from(0));
                    *slot = slot.sub(&scale.mul(coefficient));
                }
            } else {
                let slot = residual.entry(col).or_insert_with(|| SmallInt::from(0));
                *slot = slot.add(&common.mul(value));
            }
        }
        if !residual.values().all(SmallInt::is_zero) {
            return Ok(false);
        }
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unlucky_images_never_admit_a_false_identity() {
        let mut primes = large_primes(2).map(BigInt::from);
        let p = primes.next().unwrap();
        let pq = &p * primes.next().unwrap();
        // The first tail changes support, the second is indistinguishable
        // from 1 modulo BOTH primes. Only exact certification rejects it.
        for tail in [p, pq + 1] {
            let mut rows = [IntegerRow::from([(0, tail.into()), (1, 1.into())])];
            assert_eq!(certified_pivots(&mut rows, 2).unwrap(), None);
        }
    }

    #[test]
    fn insufficient_wang_height_extends_the_crt_modulus() {
        let modulus: BigInt = large_primes(2).map(BigInt::from).product();
        let n = (&modulus / 2_u8).sqrt() + BigInt::one();
        assert!(reconstruct_rational(&n, &modulus).is_none());
        let mut rows = [IntegerRow::from([(0, n.into()), (1, 1.into())])];
        let lifted = certified_pivots(&mut rows, 2).unwrap().unwrap();
        assert_eq!(lifted, rows);
    }

    #[test]
    fn crt_lifts_fractional_pivots_beyond_one_prime_and_polls_cancellation() {
        let n = 1_i64 << 47;
        let mut rows = [
            IntegerRow::from([(0, n.into()), (1, 3.into())]),
            IntegerRow::from([(1, 1.into()), (2, 5.into())]),
        ];
        let token = symrs::CancellationToken::new();
        token.cancel();
        let interrupted = symrs::with_cancellation(&token, || certified_pivots(&mut rows, 3));
        assert_eq!(interrupted, Err(Cancelled::requested()));
        let pivots = certified_pivots(&mut rows, 3).unwrap().unwrap();
        assert_eq!(
            pivots,
            [
                IntegerRow::from([(0, (-n).into()), (2, 15.into())]),
                IntegerRow::from([(0, n.into()), (1, 3.into())]),
            ]
        );
    }
}
