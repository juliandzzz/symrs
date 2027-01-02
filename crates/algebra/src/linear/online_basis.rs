//! Incremental echelon bases for streams of sparse rows or columns.
//!
//! A vector is a map from ordered labels to coefficients. Missing entries are zero;
//! no allocation depends on the largest label. Each independent input gets the
//! next zero-based index. Only the new pivot changes on insertion, so rollback
//! removes one independent input and its history, even after dependent probes.
//! All arithmetic and metering finish before a pivot becomes visible.

use std::collections::BTreeMap;
use std::convert::Infallible;

use symrs_core::Cancelled;

use super::exact_field::{CancelOnly, FieldContext, FieldError, WorkMeter, checkpoint};
use super::normal_forms::MatrixShapeError;
use crate::SmallInt;

/// Choose the least or greatest nonzero label as the leading position.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PivotDirection {
    Ascending,
    Descending,
}

/// Sparse elimination over one runtime field. The default retains a triangular
/// log, not a dense inverse. Even plain inserts can later appear in witnesses.
/// Use [`OnlineBasis::rank_only`] to omit the log and coordinate APIs entirely.
#[derive(Clone, Debug)]
pub struct OnlineBasis<T, C, K = usize, const TRACK: bool = true> {
    field: C,
    pivots: Pivots<K, FieldPivot<K, T>>,
}

/// Fraction-free echelon basis of the **rational span** of integer vectors.
/// Stored vectors have content one and positive leading coefficient. This is
/// not lattice membership: a vector and any nonzero multiple are equivalent.
#[derive(Clone, Debug)]
pub struct PrimitiveBasis<K = usize> {
    pivots: Pivots<K, BTreeMap<K, SmallInt>>,
}

/// Binary columns with caller-supplied binary preimages. Bit `i` is the bit
/// `i % 64` of word `i / 64`. Trailing zero words are optional on input and
/// omitted on output. Preimages need not have the same dimension as columns.
#[derive(Clone, Debug)]
pub struct BitBasis {
    rows: usize,
    pivots: Pivots<usize, BitPivot>,
}

impl<T, C: FieldContext<T>, K: Ord + Clone> OnlineBasis<T, C, K> {
    #[must_use]
    pub fn new(field: C, direction: PivotDirection) -> Self {
        Self {
            field,
            pivots: Pivots::new(direction),
        }
    }

    /// Insert if independent (returning `None`); otherwise return the unique
    /// coordinates in the original independent inputs, not the echelon vectors.
    pub fn insert_with_coordinates(
        &mut self,
        vector: BTreeMap<K, T>,
    ) -> Result<Option<BTreeMap<usize, T>>, FieldError<C::Error>> {
        self.insert_with_coordinates_metered(vector, &mut CancelOnly)
    }

    pub fn insert_with_coordinates_metered(
        &mut self,
        vector: BTreeMap<K, T>,
        meter: &mut impl WorkMeter,
    ) -> Result<Option<BTreeMap<usize, T>>, FieldError<C::Error>> {
        let mut factors = BTreeMap::new();
        let residual = self.reduce(vector, Some(&mut factors), meter)?;
        if residual.is_empty() {
            return self.expand(factors, meter).map(Some);
        }
        self.commit(residual, factors, meter)?;
        Ok(None)
    }

    /// Return `None` outside the span; do not extend the basis.
    pub fn coordinates(
        &self,
        vector: BTreeMap<K, T>,
    ) -> Result<Option<BTreeMap<usize, T>>, FieldError<C::Error>> {
        self.coordinates_metered(vector, &mut CancelOnly)
    }

    pub fn coordinates_metered(
        &self,
        vector: BTreeMap<K, T>,
        meter: &mut impl WorkMeter,
    ) -> Result<Option<BTreeMap<usize, T>>, FieldError<C::Error>> {
        let mut factors = BTreeMap::new();
        if !self.reduce(vector, Some(&mut factors), meter)?.is_empty() {
            return Ok(None);
        }
        self.expand(factors, meter).map(Some)
    }

    // Pivot i equals input i minus a combination of older pivots. Processing
    // only reachable indices, newest first, merges all paths before expansion.
    fn expand(
        &self,
        mut pending: BTreeMap<usize, T>,
        meter: &mut impl WorkMeter,
    ) -> Result<BTreeMap<usize, T>, FieldError<C::Error>> {
        let mut coordinates = BTreeMap::new();
        while let Some((index, weight)) = pending.pop_last() {
            checkpoint(meter, 1)?;
            if self
                .field
                .try_is_zero(&weight)
                .map_err(FieldError::Arithmetic)?
            {
                continue;
            }
            self.subtract(
                &mut pending,
                &weight,
                self.pivots.history(index).iter(),
                meter,
            )?;
            coordinates.insert(index, weight);
        }
        Ok(coordinates)
    }
}

impl<T, C: FieldContext<T>, K: Ord + Clone> OnlineBasis<T, C, K, false> {
    /// Retain the echelon vectors without any reduction history.
    #[must_use]
    pub fn rank_only(field: C, direction: PivotDirection) -> Self {
        Self {
            field,
            pivots: Pivots::new(direction),
        }
    }
}

impl<T, C: FieldContext<T>, K: Ord + Clone, const TRACK: bool> OnlineBasis<T, C, K, TRACK> {
    #[must_use]
    pub fn rank(&self) -> usize {
        self.pivots.rank()
    }

    /// Leading label and unscaled echelon vector in insertion order. Its
    /// leading entry is the pivot factor before any division.
    #[must_use]
    pub fn pivot(&self, index: usize) -> Option<(&K, &BTreeMap<K, T>)> {
        self.pivots
            .by_index(index)
            .map(|(key, pivot)| (key, &pivot.vector))
    }

    /// Number of coefficients in the echelon vector and its triangular history.
    #[must_use]
    pub fn pivot_entry_count(&self, index: usize) -> Option<usize> {
        self.pivots
            .by_index(index)
            .map(|(_, pivot)| pivot.vector.len() + pivot.factors.len())
    }

    /// Unscaled pivot factors in acceptance order, paired with their labels.
    /// A determinant also needs the sign of the pivot-label permutation.
    pub fn pivot_factors(&self) -> impl DoubleEndedIterator<Item = (&K, &T)> {
        self.pivots.factors()
    }

    /// Remove the latest independent input and return its pivot label.
    pub fn rollback(&mut self) -> Option<K> {
        self.pivots.rollback()
    }

    /// Return the new pivot label, or `None` if the vector was dependent.
    pub fn insert(&mut self, vector: BTreeMap<K, T>) -> Result<Option<K>, FieldError<C::Error>> {
        self.insert_metered(vector, &mut CancelOnly)
    }

    pub fn insert_metered(
        &mut self,
        vector: BTreeMap<K, T>,
        meter: &mut impl WorkMeter,
    ) -> Result<Option<K>, FieldError<C::Error>> {
        let mut factors = BTreeMap::new();
        let residual = self.reduce(vector, TRACK.then_some(&mut factors), meter)?;
        self.commit(residual, factors, meter)
    }

    /// Fully reduce, including pivot positions beyond a free leading entry.
    pub fn remainder(
        &self,
        vector: BTreeMap<K, T>,
    ) -> Result<BTreeMap<K, T>, FieldError<C::Error>> {
        self.remainder_metered(vector, &mut CancelOnly)
    }

    pub fn remainder_metered(
        &self,
        vector: BTreeMap<K, T>,
        meter: &mut impl WorkMeter,
    ) -> Result<BTreeMap<K, T>, FieldError<C::Error>> {
        self.reduce(vector, None, meter)
    }

    fn reduce(
        &self,
        mut vector: BTreeMap<K, T>,
        mut factors: Option<&mut BTreeMap<usize, T>>,
        meter: &mut impl WorkMeter,
    ) -> Result<BTreeMap<K, T>, FieldError<C::Error>> {
        checkpoint(meter, 1)?;
        let mut remainder = BTreeMap::new();
        while let Some((key, value)) = self.pivots.pop(&mut vector) {
            checkpoint(meter, 1)?;
            if self
                .field
                .try_is_zero(&value)
                .map_err(FieldError::Arithmetic)?
            {
                continue;
            }
            let Some((index, pivot)) = self.pivots.get(&key) else {
                remainder.insert(key, value);
                continue;
            };
            let scale = self
                .field
                .mul(&value, &pivot.inverse)
                .map_err(FieldError::Arithmetic)?;
            let mut tail = pivot.vector.iter();
            match self.pivots.direction {
                PivotDirection::Ascending => tail.next(),
                PivotDirection::Descending => tail.next_back(),
            };
            self.subtract(&mut vector, &scale, tail, meter)?;
            if let Some(log) = &mut factors {
                log.insert(index, scale);
            }
        }
        Ok(remainder)
    }

    // Zero tests are deferred until the next pop, including for cancellations
    // between different paths in the triangular log.
    fn subtract<'a, L: Ord + Clone + 'a>(
        &self,
        target: &mut BTreeMap<L, T>,
        scale: &T,
        source: impl Iterator<Item = (&'a L, &'a T)>,
        meter: &mut impl WorkMeter,
    ) -> Result<(), FieldError<C::Error>>
    where
        T: 'a,
    {
        for (key, coefficient) in source {
            checkpoint(meter, 1)?;
            let product = self
                .field
                .mul(scale, coefficient)
                .map_err(FieldError::Arithmetic)?;
            let entry = target
                .entry(key.clone())
                .or_insert_with(|| self.field.zero());
            *entry = self
                .field
                .sub(entry, &product)
                .map_err(FieldError::Arithmetic)?;
        }
        Ok(())
    }

    fn commit(
        &mut self,
        vector: BTreeMap<K, T>,
        factors: BTreeMap<usize, T>,
        meter: &mut impl WorkMeter,
    ) -> Result<Option<K>, FieldError<C::Error>> {
        let Some((key, value)) = self.pivots.leading(&vector) else {
            return Ok(None);
        };
        checkpoint(meter, 1)?;
        let inverse = self
            .field
            .try_inverse(value)
            .map_err(FieldError::Arithmetic)?
            .ok_or(FieldError::NonUnit)?;
        let key = key.clone();
        self.pivots.push(
            key.clone(),
            FieldPivot {
                vector,
                inverse,
                factors,
            },
        );
        Ok(Some(key))
    }
}

impl<K: Ord + Clone> PrimitiveBasis<K> {
    #[must_use]
    pub fn new(direction: PivotDirection) -> Self {
        Self {
            pivots: Pivots::new(direction),
        }
    }

    #[must_use]
    pub fn rank(&self) -> usize {
        self.pivots.rank()
    }

    /// Leading label and primitive vector in insertion order.
    #[must_use]
    pub fn pivot(&self, index: usize) -> Option<(&K, &BTreeMap<K, SmallInt>)> {
        self.pivots.by_index(index)
    }

    pub fn rollback(&mut self) -> Option<K> {
        self.pivots.rollback()
    }

    /// Insert a sparse integer vector, returning its new pivot if independent.
    pub fn insert(&mut self, vector: BTreeMap<K, SmallInt>) -> Result<Option<K>, Cancelled> {
        self.insert_metered(vector, &mut CancelOnly)
    }

    pub fn insert_metered(
        &mut self,
        mut vector: BTreeMap<K, SmallInt>,
        meter: &mut impl WorkMeter,
    ) -> Result<Option<K>, Cancelled> {
        checkpoint(meter, 1)?;
        self.normalize(&mut vector, meter)?;
        while let Some((key, value)) = self.pivots.leading(&vector) {
            checkpoint(meter, 1)?;
            let Some((_, pivot)) = self.pivots.get(key) else {
                let key = key.clone();
                self.pivots.push(key.clone(), vector);
                return Ok(Some(key));
            };
            // Use the least common leading multiple before removing content.
            let head = &pivot[key];
            let gcd = value.gcd(head);
            let multiplier = head.div_exact(&gcd).expect("gcd divides pivot");
            let scale = value
                .div_exact(&gcd)
                .expect("gcd divides leading coefficient");
            if !multiplier.is_one() {
                for entry in vector.values_mut() {
                    checkpoint(meter, 1)?;
                    *entry = entry.mul(&multiplier);
                }
            }
            for (label, coefficient) in pivot {
                checkpoint(meter, 1)?;
                let entry = vector
                    .entry(label.clone())
                    .or_insert_with(|| SmallInt::from(0));
                *entry = entry.sub(&scale.mul(coefficient));
            }
            self.normalize(&mut vector, meter)?;
        }
        Ok(None)
    }

    fn normalize(
        &self,
        vector: &mut BTreeMap<K, SmallInt>,
        meter: &mut impl WorkMeter,
    ) -> Result<(), Cancelled> {
        let mut content = SmallInt::from(0);
        let mut zeros = Vec::new();
        for (key, value) in vector.iter() {
            checkpoint(meter, 1)?;
            if value.is_zero() {
                zeros.push(key.clone());
            } else if !content.is_one() {
                content = content.gcd(value);
            }
        }
        for key in zeros {
            checkpoint(meter, 1)?;
            vector.remove(&key);
        }
        let Some((_, head)) = self.pivots.leading(vector) else {
            return Ok(());
        };
        if head.is_negative() {
            content = content.neg();
        }
        if !content.is_one() {
            for value in vector.values_mut() {
                checkpoint(meter, 1)?;
                *value = value
                    .div_exact(&content)
                    .expect("content divides every entry");
            }
        }
        Ok(())
    }
}

impl BitBasis {
    #[must_use]
    pub fn new(rows: usize, direction: PivotDirection) -> Self {
        Self {
            rows,
            pivots: Pivots::new(direction),
        }
    }

    #[must_use]
    pub fn rank(&self) -> usize {
        self.pivots.rank()
    }

    pub fn rollback(&mut self) -> Option<usize> {
        self.pivots.rollback()
    }

    /// Return the XOR relation among the supplied preimages if dependent,
    /// or `None` for a new pivot. Supply empty preimages for rank alone.
    pub fn insert(
        &mut self,
        column: Vec<u64>,
        preimage: Vec<u64>,
    ) -> Result<Option<Vec<u64>>, FieldError<Infallible>> {
        self.insert_metered(column, preimage, &mut CancelOnly)
    }

    pub fn insert_metered(
        &mut self,
        column: Vec<u64>,
        preimage: Vec<u64>,
        meter: &mut impl WorkMeter,
    ) -> Result<Option<Vec<u64>>, FieldError<Infallible>> {
        let (key, reduced) = self.reduce(column, preimage, meter)?;
        if let Some(key) = key {
            self.pivots.push(key, reduced);
            return Ok(None);
        }
        Ok(Some(reduced.preimage))
    }

    /// Lift a target to the supplied preimages, or return `None` outside the span.
    pub fn solve(&self, target: Vec<u64>) -> Result<Option<Vec<u64>>, FieldError<Infallible>> {
        self.solve_metered(target, &mut CancelOnly)
    }

    pub fn solve_metered(
        &self,
        target: Vec<u64>,
        meter: &mut impl WorkMeter,
    ) -> Result<Option<Vec<u64>>, FieldError<Infallible>> {
        let (key, reduced) = self.reduce(target, Vec::new(), meter)?;
        Ok(key.is_none().then_some(reduced.preimage))
    }

    fn reduce(
        &self,
        mut column: Vec<u64>,
        mut preimage: Vec<u64>,
        meter: &mut impl WorkMeter,
    ) -> Result<(Option<usize>, BitPivot), FieldError<Infallible>> {
        checkpoint(meter, 1)?;
        trim(&mut column, meter)?;
        trim(&mut preimage, meter)?;
        if let Some(&word) = column.last() {
            let entries = (column.len() - 1)
                .checked_mul(64)
                .and_then(|offset| offset.checked_add(word.ilog2() as usize + 1))
                .ok_or(MatrixShapeError::SizeOverflow {
                    rows: column.len(),
                    cols: 64,
                })?;
            if entries > self.rows {
                return Err(MatrixShapeError::EntryCount {
                    rows: self.rows,
                    cols: 1,
                    entries,
                }
                .into());
            }
        }
        let mut first = 0;
        while let Some(&last) = column.last() {
            checkpoint(meter, 1)?;
            let key = match self.pivots.direction {
                PivotDirection::Ascending => {
                    while column[first] == 0 {
                        checkpoint(meter, 1)?;
                        first += 1;
                    }
                    first * 64 + column[first].trailing_zeros() as usize
                }
                PivotDirection::Descending => (column.len() - 1) * 64 + last.ilog2() as usize,
            };
            let Some((_, pivot)) = self.pivots.get(&key) else {
                return Ok((Some(key), BitPivot { column, preimage }));
            };
            xor(&mut column, &pivot.column, first, meter)?;
            xor(&mut preimage, &pivot.preimage, 0, meter)?;
        }
        Ok((None, BitPivot { column, preimage }))
    }
}

#[derive(Clone, Debug)]
struct FieldPivot<K, T> {
    vector: BTreeMap<K, T>,
    inverse: T,
    factors: BTreeMap<usize, T>,
}

#[derive(Clone, Debug)]
struct BitPivot {
    column: Vec<u64>,
    preimage: Vec<u64>,
}

#[derive(Clone, Debug)]
struct Pivots<K, P> {
    direction: PivotDirection,
    indices: BTreeMap<K, usize>,
    entries: Vec<(K, P)>,
}

impl<K: Ord + Clone, P> Pivots<K, P> {
    fn new(direction: PivotDirection) -> Self {
        Self {
            direction,
            indices: BTreeMap::new(),
            entries: Vec::new(),
        }
    }

    fn get(&self, key: &K) -> Option<(usize, &P)> {
        let &index = self.indices.get(key)?;
        Some((index, &self.entries[index].1))
    }

    fn push(&mut self, key: K, pivot: P) {
        self.indices.insert(key.clone(), self.entries.len());
        self.entries.push((key, pivot));
    }

    fn rollback(&mut self) -> Option<K> {
        let (key, _) = self.entries.pop()?;
        self.indices.remove(&key);
        Some(key)
    }

    fn rank(&self) -> usize {
        self.entries.len()
    }

    fn by_index(&self, index: usize) -> Option<(&K, &P)> {
        self.entries.get(index).map(|(key, pivot)| (key, pivot))
    }

    fn leading<'a, T>(&self, vector: &'a BTreeMap<K, T>) -> Option<(&'a K, &'a T)> {
        match self.direction {
            PivotDirection::Ascending => vector.first_key_value(),
            PivotDirection::Descending => vector.last_key_value(),
        }
    }

    fn pop<T>(&self, vector: &mut BTreeMap<K, T>) -> Option<(K, T)> {
        match self.direction {
            PivotDirection::Ascending => vector.pop_first(),
            PivotDirection::Descending => vector.pop_last(),
        }
    }
}

impl<K: Ord, T> Pivots<K, FieldPivot<K, T>> {
    fn factors(&self) -> impl DoubleEndedIterator<Item = (&K, &T)> {
        self.entries
            .iter()
            .map(|(key, pivot)| (key, &pivot.vector[key]))
    }

    fn history(&self, index: usize) -> &BTreeMap<usize, T> {
        &self.entries[index].1.factors
    }
}

fn trim(words: &mut Vec<u64>, meter: &mut impl WorkMeter) -> Result<(), Cancelled> {
    while words.last() == Some(&0) {
        checkpoint(meter, 1)?;
        words.pop();
    }
    Ok(())
}

fn xor(
    target: &mut Vec<u64>,
    source: &[u64],
    first: usize,
    meter: &mut impl WorkMeter,
) -> Result<(), Cancelled> {
    for (i, &word) in source.iter().enumerate().skip(first) {
        checkpoint(meter, 1)?;
        if i == target.len() {
            target.push(word);
        } else {
            target[i] ^= word;
        }
    }
    trim(target, meter)
}

#[cfg(test)]
mod tests {
    use super::PivotDirection::{Ascending, Descending};
    use super::*;
    use crate::linear::{
        exact_field::{CanonicalField, rref_with},
        normal_forms::DenseMatrix,
    };
    use crate::{RationalField, Zp64};
    use num_bigint::BigInt;
    use num_rational::BigRational;
    use symrs_core::{CancellationToken, with_cancellation};

    fn q(n: i64) -> BigRational {
        BigRational::from_integer(n.into())
    }

    #[test]
    fn mixed_insertions_replay_original_columns_after_rollback() {
        let mut basis = OnlineBasis::new(CanonicalField::<BigRational>::new(), Ascending);
        let a = BTreeMap::from([(4, q(2)), (6, q(1))]);
        let b = BTreeMap::from([(4, q(3)), (6, q(7)), (9, q(1))]);
        let target = BTreeMap::from([(4, q(1)), (6, q(17)), (9, q(3))]);
        let expected = BTreeMap::from([(0, q(-4)), (1, q(3))]);
        assert_eq!(basis.insert(a.clone()).unwrap(), Some(4));
        assert_eq!(basis.insert_with_coordinates(b.clone()).unwrap(), None);
        assert_eq!(basis.pivot_entry_count(0), Some(2));
        assert_eq!(basis.pivot_entry_count(1), Some(3));
        assert_eq!(
            basis.insert_with_coordinates(target.clone()).unwrap(),
            Some(expected.clone())
        );
        assert_eq!(basis.rank(), 2);
        assert_eq!(
            basis
                .pivot_factors()
                .map(|(_, v)| v.clone())
                .collect::<Vec<_>>(),
            [q(2), q(11) / q(2)]
        );
        assert_eq!(basis.rollback(), Some(6));
        assert_eq!(basis.coordinates(target.clone()).unwrap(), None);
        assert!(basis.pivot(1).is_none());
        assert_eq!(basis.pivot_entry_count(1), None);
        assert_eq!(basis.insert(b).unwrap(), Some(6));
        assert_eq!(basis.coordinates(target.clone()).unwrap(), Some(expected));
        let mut outside = target;
        outside.insert(1, q(5));
        assert_eq!(
            basis.remainder(outside).unwrap(),
            BTreeMap::from([(1, q(5))])
        );
        assert_eq!(basis.insert(a).unwrap(), None);
        assert_eq!(basis.rollback(), Some(6));
        assert_eq!(basis.rollback(), Some(4));
        assert_eq!(basis.rollback(), None);
        assert_eq!(
            basis
                .insert_with_coordinates(BTreeMap::from([(7, q(0))]))
                .unwrap(),
            Some(BTreeMap::new())
        );
    }

    #[test]
    fn both_orders_match_batch_pivots_and_reconstruct_every_input() {
        let field = Zp64::new(101).unwrap();
        let width = 73;
        let rows: Vec<Vec<u64>> = (0..144)
            .map(|i| {
                let seed = i * 19 % 53;
                (0..width)
                    .map(|j| {
                        if (j + seed * 3) % 7 < 2 {
                            ((seed * seed + 3 * j * j + seed * j + 1) % 101) as u64
                        } else {
                            0
                        }
                    })
                    .collect()
            })
            .collect();
        for direction in [Ascending, Descending] {
            let mut basis = OnlineBasis::new(field, direction);
            let mut rank_only = OnlineBasis::rank_only(field, direction);
            let mut independent: Vec<&[u64]> = Vec::new();
            let mut entries = Vec::new();
            for row in &rows {
                if direction == Ascending {
                    entries.extend_from_slice(row);
                } else {
                    entries.extend(row.iter().rev().copied());
                }
                let vector: BTreeMap<_, _> = row.iter().copied().enumerate().collect();
                let pivot = rank_only.insert(vector.clone()).unwrap();
                let witness = basis.insert_with_coordinates(vector).unwrap();
                assert_eq!(witness.is_none(), pivot.is_some());
                if let Some(weights) = witness {
                    let mut reconstructed = vec![0; width];
                    for (i, factor) in weights {
                        assert_ne!(factor, 0);
                        for (out, &value) in reconstructed.iter_mut().zip(independent[i]) {
                            *out = field.add(*out, field.mul(factor, value));
                        }
                    }
                    assert_eq!(&reconstructed, row);
                } else {
                    independent.push(row);
                }
            }
            let matrix = DenseMatrix::new(rows.len(), width, entries).unwrap();
            let batch = rref_with(&field, matrix).unwrap();
            let mut pivots: Vec<_> = basis
                .pivot_factors()
                .map(|(&key, _)| {
                    if direction == Ascending {
                        key
                    } else {
                        width - 1 - key
                    }
                })
                .collect();
            pivots.sort_unstable();
            assert_eq!(pivots, batch.pivots);
            assert_eq!(rank_only.rank(), batch.pivots.len());
            assert_eq!(rank_only.rollback(), basis.rollback());
        }
    }

    #[test]
    fn fraction_free_vectors_have_positive_primitive_heads_and_rational_rank() {
        let huge = BigInt::from(1) << 192usize;
        let rows = [[-2, 3, 0], [5, 0, 5], [6, -3, 4], [0, 0, 0]];
        let matrix = DenseMatrix::new(4, 3, rows.into_iter().flatten().map(q).collect()).unwrap();
        let expected = rref_with(&RationalField, matrix).unwrap().pivots.len();
        for direction in [Ascending, Descending] {
            let mut basis = PrimitiveBasis::new(direction);
            for row in rows {
                let vector = row
                    .into_iter()
                    .enumerate()
                    .map(|(i, n)| (i, SmallInt::from(&huge * n)))
                    .collect();
                basis.insert(vector).unwrap();
            }
            assert_eq!(basis.rank(), expected);
            for i in 0..expected {
                let (key, vector) = basis.pivot(i).unwrap();
                assert!(!vector[key].is_negative());
                assert!(vector.values().all(|v| !v.is_zero()));
                assert!(
                    vector
                        .values()
                        .fold(SmallInt::from(0), |g, v| g.gcd(v))
                        .is_one()
                );
            }
            if direction == Ascending {
                assert_eq!(
                    basis.pivot(1).unwrap().1,
                    &BTreeMap::from([(1, SmallInt::from(3)), (2, SmallInt::from(2))])
                );
            }
            assert!(basis.rollback().is_some());
            assert_eq!(basis.rank(), 1);
        }
    }

    #[test]
    fn packed_relations_and_lifts_cross_word_boundaries() {
        for direction in [Ascending, Descending] {
            let mut basis = BitBasis::new(129, direction);
            let a = vec![1 << 63, 1, 1, 0];
            let b = vec![1 << 63, 2, 1];
            assert_eq!(basis.insert(a.clone(), vec![0, 4]).unwrap(), None);
            assert_eq!(basis.insert(b.clone(), vec![1]).unwrap(), None);
            assert_eq!(
                basis.insert(vec![0, 3, 0], vec![2]).unwrap(),
                Some(vec![3, 4])
            );
            assert_eq!(basis.solve(vec![0, 3]).unwrap(), Some(vec![1, 4]));
            assert_eq!(basis.solve(b.clone()).unwrap(), Some(vec![1]));
            assert_eq!(basis.solve(vec![0; 7]).unwrap(), Some(Vec::new()));
            assert!(matches!(
                basis.insert(vec![0, 0, 2], vec![]),
                Err(FieldError::Shape(_))
            ));
            assert_eq!(basis.rank(), 2);
            assert_eq!(
                basis.rollback(),
                Some(if direction == Ascending { 64 } else { 65 })
            );
            assert_eq!(basis.solve(b).unwrap(), None);
            assert_eq!(basis.solve(a).unwrap(), Some(vec![0, 4]));
        }
        let mut empty = BitBasis::new(0, Ascending);
        assert_eq!(empty.insert(vec![], vec![8, 0]).unwrap(), Some(vec![8]));
        assert!(matches!(empty.solve(vec![1]), Err(FieldError::Shape(_))));
    }

    #[test]
    fn binary_rank_matches_batch_on_rectangular_packed_columns() {
        let mut state = 0x1234_5678_89ab_cdefu64;
        let mut columns = Vec::new();
        let mut entries = Vec::new();
        for _ in 0..96 {
            let words: Vec<_> = (0..3)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    state
                })
                .collect();
            entries.extend((0..192).map(|i| (words[i / 64] >> (i % 64)) & 1));
            columns.push(words);
        }
        let matrix = DenseMatrix::new(columns.len(), 192, entries).unwrap();
        let batch = rref_with(&Zp64::new(2).unwrap(), matrix).unwrap();
        for direction in [Ascending, Descending] {
            let mut basis = BitBasis::new(192, direction);
            for column in &columns {
                basis.insert(column.clone(), Vec::new()).unwrap();
            }
            assert_eq!(basis.rank(), batch.pivots.len());
            for pair in columns.windows(2) {
                let dependent = pair[0].iter().zip(&pair[1]).map(|(a, b)| a ^ b).collect();
                assert_eq!(basis.insert(dependent, vec![1]).unwrap(), Some(vec![1]));
            }
        }
    }

    #[test]
    fn sparse_chain_charges_linear_work_even_with_a_dense_final_witness() {
        // Column i is e_(i-1) + e_i. Its echelon vector is a singleton,
        // but eager coordinates for all pivots would be quadratic.
        let n = 4096usize;
        let mut work = 0usize;
        let mut meter = |units: usize| -> Result<(), Cancelled> {
            work += units;
            Ok(())
        };
        let mut basis = OnlineBasis::new(Zp64::new(101).unwrap(), Ascending);
        for i in 0..n {
            let mut vector = BTreeMap::from([(i, 1)]);
            if i != 0 {
                vector.insert(i - 1, 1);
            }
            assert_eq!(basis.insert_metered(vector, &mut meter).unwrap(), Some(i));
        }
        let target = BTreeMap::from([(n - 1, 1)]);
        // The target reduces in one pivot; only history replay exceeds this budget.
        assert!(matches!(
            basis.insert_with_coordinates_metered(target.clone(), &mut budget(100)),
            Err(FieldError::Cancelled(_))
        ));
        assert_eq!(basis.rank(), n);
        let weights = basis
            .coordinates_metered(target, &mut meter)
            .unwrap()
            .unwrap();
        assert_eq!(weights.len(), n);
        for (index, weight) in weights {
            assert_eq!(
                weight,
                if (n - 1 - index).is_multiple_of(2) {
                    1
                } else {
                    100
                }
            );
        }
        assert!((n..20 * n).contains(&work));
        assert_eq!(
            basis.insert(BTreeMap::from([(usize::MAX, 1)])).unwrap(),
            Some(usize::MAX)
        );
    }

    fn budget(mut remaining: usize) -> impl WorkMeter {
        move |units: usize| {
            remaining = remaining
                .checked_sub(units)
                .ok_or_else(Cancelled::requested)?;
            Ok(())
        }
    }

    #[test]
    fn mid_operation_cancellation_is_atomic_across_all_backends() {
        let mut basis = OnlineBasis::new(Zp64::new(7).unwrap(), Ascending);
        basis.insert((0..2048).map(|i| (i, 1)).collect()).unwrap();
        let target = BTreeMap::from([(0, 1)]);
        assert!(matches!(
            basis.insert_with_coordinates_metered(target.clone(), &mut budget(100)),
            Err(FieldError::Cancelled(_))
        ));
        assert_eq!(basis.rank(), 1);
        assert_eq!(basis.insert(target).unwrap(), Some(1));

        let mut primitive = PrimitiveBasis::new(Descending);
        let vector = (0..4096).map(|i| (i, SmallInt::from(-6))).collect();
        assert_eq!(
            primitive.insert_metered(vector, &mut budget(4200)),
            Err(Cancelled::requested())
        );
        assert_eq!(primitive.rank(), 0);

        let mut bits = BitBasis::new(65536, Descending);
        bits.insert(vec![u64::MAX; 1024], vec![1]).unwrap();
        let mut candidate = vec![u64::MAX; 1024];
        candidate[0] = 0;
        assert!(matches!(
            bits.insert_metered(candidate.clone(), vec![2], &mut budget(50)),
            Err(FieldError::Cancelled(_))
        ));
        assert_eq!(bits.rank(), 1);
        assert_eq!(bits.insert(candidate, vec![2]).unwrap(), None);
        assert_eq!(bits.solve(vec![u64::MAX]).unwrap(), Some(vec![3]));

        let token = CancellationToken::new();
        token.cancel();
        with_cancellation(&token, || {
            assert!(matches!(
                basis.insert(BTreeMap::new()),
                Err(FieldError::Cancelled(_))
            ));
            assert!(matches!(
                bits.solve(Vec::new()),
                Err(FieldError::Cancelled(_))
            ));
            assert_eq!(
                primitive.insert(BTreeMap::new()),
                Err(Cancelled::requested())
            );
        });
    }

    #[test]
    fn inconclusive_probes_are_not_silently_classified_as_zero_or_nonunits() {
        struct Probes;
        impl FieldContext<i32> for Probes {
            type Error = &'static str;
            fn zero(&self) -> i32 {
                0
            }
            fn one(&self) -> i32 {
                1
            }
            fn is_zero(&self, x: &i32) -> bool {
                *x == 0
            }
            fn neg(&self, x: &i32) -> i32 {
                -x
            }
            fn sub(&self, x: &i32, y: &i32) -> Result<i32, Self::Error> {
                Ok(x - y)
            }
            fn mul(&self, x: &i32, y: &i32) -> Result<i32, Self::Error> {
                x.checked_mul(*y).ok_or("overflow")
            }
            fn try_inv(&self, x: &i32) -> Option<i32> {
                (*x == 1).then_some(1)
            }
            fn try_is_zero(&self, x: &i32) -> Result<bool, Self::Error> {
                if *x == 3 {
                    Err("zero probe")
                } else {
                    Ok(self.is_zero(x))
                }
            }
            fn try_inverse(&self, x: &i32) -> Result<Option<i32>, Self::Error> {
                if *x == 4 {
                    Err("inverse probe")
                } else {
                    Ok(self.try_inv(x))
                }
            }
        }
        let mut basis = OnlineBasis::new(Probes, Ascending);
        basis.insert(BTreeMap::from([("a", 1), ("b", 2)])).unwrap();
        for (vector, error) in [
            (BTreeMap::from([("b", 2)]), FieldError::NonUnit),
            (
                BTreeMap::from([("b", 3)]),
                FieldError::Arithmetic("zero probe"),
            ),
            (
                BTreeMap::from([("b", 4)]),
                FieldError::Arithmetic("inverse probe"),
            ),
            (
                BTreeMap::from([("a", i32::MAX)]),
                FieldError::Arithmetic("overflow"),
            ),
        ] {
            assert_eq!(basis.insert(vector), Err(error));
            assert_eq!(basis.rank(), 1);
        }
    }
}
