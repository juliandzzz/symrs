//! Rank-revealing PLUQ with an implicit column permutation (pivots first).
//! The pivot block in permuted row order is L U, with unit upper U.
//! Store -L below the diagonal and reciprocal pivots on the diagonal.

use std::convert::Infallible;
use std::ops::Range;

use num_bigint::BigInt;
use symrs_core::{Cancelled, check_cancelled};

use super::{DenseMatrix, gemm};
use crate::linear::dense_entry_count;
use crate::linear::exact_field::{
    CancelOnly, ExactFieldRref, FieldError, MatrixField, WorkMeter, check_pivot_cols, checkpoint,
    kernel_basis,
};
use crate::linear::normal_forms::MatrixShapeError;
use crate::modular::Zp64;

type ResidueResult<T> = Result<T, FieldError<Infallible>>;

// The row-wise panel has less packing overhead for short, cache-resident matrices.
const PANEL: usize = 128;
const TRSM_LEAF: usize = 32;

#[derive(Clone, Copy)]
enum Triangle {
    Lower,
    UnitUpper,
}

pub(super) enum RowOrder {
    Original,
    Pivot,
}

/// Packed rank-revealing factors. Reuse a factorization for multiple right
/// hand sides or consume it to construct the reduced matrix.
#[derive(Debug)]
pub struct Echelon {
    pub(super) pivots: Vec<usize>,
    rows: Vec<usize>,
    pub(super) determinant: u64,
    pub(super) field: Zp64,
    entries: Vec<u64>,
    nrows: usize,
    stride: usize,
}

/// Invert a square integer matrix modulo a prime. Returns canonical residues
/// or `None` if the matrix is nonsquare or singular over this field.
pub fn invert_mod_p(
    a: &DenseMatrix<BigInt>,
    field: Zp64,
) -> Result<Option<DenseMatrix<u64>>, Cancelled> {
    if a.rows() != a.cols() {
        return Ok(None);
    }
    let image = Echelon::compute(a, field)?;
    if !image.full_column_rank() {
        return Ok(None);
    }
    let inverse = image.inverse(RowOrder::Original)?;
    Ok(Some(
        DenseMatrix::new(a.rows(), a.cols(), inverse).expect("square inverse has input shape"),
    ))
}

/// Determinant of a residue matrix, or `None` for a nonsquare input.
pub fn determinant_mod_p_residues(a: &DenseMatrix<u64>, field: Zp64) -> ResidueResult<Option<u64>> {
    check_cancelled()?;
    if a.rows() != a.cols() {
        return Ok(None);
    }
    Ok(Echelon::from_matrix(a, field)?.determinant())
}

/// RREF in the original shape, in increasing pivot order.
pub fn rref_mod_p_residues(
    a: &DenseMatrix<u64>,
    field: Zp64,
) -> ResidueResult<ExactFieldRref<u64>> {
    Echelon::from_matrix(a, field)?.into_rref()
}

/// Right kernel in increasing free-column order.
pub fn nullspace_mod_p_residues(a: &DenseMatrix<u64>, field: Zp64) -> ResidueResult<Vec<Vec<u64>>> {
    let reduced = rref_mod_p_residues(a, field)?;
    kernel_basis(&field, &reduced, &mut CancelOnly)
}

// Both public prime contexts have a u64 carrier. Select the packed solver
// here, without coupling either scalar implementation to the PLUQ layout.
trait PrimeResidues: crate::linear::FieldContext<u64, Error = Infallible> {
    fn residue_field(&self) -> Zp64;
}

impl PrimeResidues for Zp64 {
    fn residue_field(&self) -> Zp64 {
        *self
    }
}

impl PrimeResidues for crate::PrimeField {
    fn residue_field(&self) -> Zp64 {
        Zp64::new(self.characteristic()).expect("PrimeField has prime characteristic")
    }
}

impl<F: PrimeResidues> MatrixField<u64> for F {
    fn rank(&self, a: &DenseMatrix<u64>) -> ResidueResult<usize> {
        Ok(Echelon::from_matrix(a, self.residue_field())?.rank())
    }
    fn rref(&self, a: &DenseMatrix<u64>) -> ResidueResult<ExactFieldRref<u64>> {
        rref_mod_p_residues(a, self.residue_field())
    }
    fn rref_augmented(
        &self,
        matrix: DenseMatrix<u64>,
        pivot_cols: usize,
    ) -> ResidueResult<ExactFieldRref<u64>> {
        check_pivot_cols(pivot_cols, matrix.cols())?;
        let (rows, cols) = (matrix.rows(), matrix.cols());
        let mut entries = matrix.into_entries();
        let field = self.residue_field();
        normalize(&mut entries, field, &mut CancelOnly)?;
        Echelon::factor(entries, rows, cols, pivot_cols, field, &mut CancelOnly)?.into_rref()
    }
    fn nullspace(&self, a: &DenseMatrix<u64>) -> ResidueResult<Vec<Vec<u64>>> {
        nullspace_mod_p_residues(a, self.residue_field())
    }
    fn determinant(&self, a: &DenseMatrix<u64>) -> ResidueResult<Option<u64>> {
        determinant_mod_p_residues(a, self.residue_field())
    }
    fn solve(
        &self,
        a: &DenseMatrix<u64>,
        rhs: &DenseMatrix<u64>,
    ) -> ResidueResult<Option<DenseMatrix<u64>>> {
        check_cancelled()?;
        if a.rows() != a.cols() || rhs.rows() != a.rows() {
            return Ok(None);
        }
        Echelon::from_matrix(a, self.residue_field())?.solve(rhs)
    }
    fn inverse(&self, a: &DenseMatrix<u64>) -> ResidueResult<Option<DenseMatrix<u64>>> {
        check_cancelled()?;
        if a.rows() != a.cols() {
            return Ok(None);
        }
        let image = Echelon::from_matrix(a, self.residue_field())?;
        if !image.full_column_rank() {
            return Ok(None);
        }
        let entries = image.inverse(RowOrder::Original)?;
        Ok(Some(DenseMatrix::new(a.rows(), a.cols(), entries)?))
    }
}

fn normalize(
    entries: &mut [u64],
    field: Zp64,
    meter: &mut impl WorkMeter,
) -> Result<(), Cancelled> {
    checkpoint(meter, 1)?;
    for block in entries.chunks_mut(4096) {
        checkpoint(meter, block.len())?;
        for x in block {
            if *x >= field.characteristic() {
                *x = field.normalize(*x);
            }
        }
    }
    Ok(())
}

impl Echelon {
    /// Factor row-major residues directly, reducing arbitrary representatives
    /// once on input. No integer-image construction or lifting is involved.
    pub fn compute_residues(
        entries: &[u64],
        rows: usize,
        cols: usize,
        field: Zp64,
    ) -> ResidueResult<Self> {
        Self::compute_residues_metered(entries, rows, cols, field, &mut CancelOnly)
    }

    pub fn compute_residues_metered(
        entries: &[u64],
        rows: usize,
        cols: usize,
        field: Zp64,
        meter: &mut impl WorkMeter,
    ) -> ResidueResult<Self> {
        checkpoint(meter, 1)?;
        let size = dense_entry_count::<u64>(rows, cols)
            .ok_or(MatrixShapeError::SizeOverflow { rows, cols })?;
        if size != entries.len() {
            return Err(MatrixShapeError::EntryCount {
                rows,
                cols,
                entries: entries.len(),
            }
            .into());
        }
        let mut entries = entries.to_vec();
        normalize(&mut entries, field, meter)?;
        Ok(Self::factor(entries, rows, cols, cols, field, meter)?)
    }

    #[must_use]
    pub fn rank(&self) -> usize {
        self.pivots.len()
    }

    /// Indices in the original matrix, in elimination order.
    #[must_use]
    pub fn pivot_rows(&self) -> &[usize] {
        &self.rows[..self.rank()]
    }

    pub(super) fn remaining_rows(&self) -> &[usize] {
        &self.rows[self.rank()..]
    }

    #[must_use]
    pub fn pivot_columns(&self) -> &[usize] {
        &self.pivots
    }

    #[must_use]
    pub fn determinant(&self) -> Option<u64> {
        (self.nrows == self.stride).then_some(self.determinant)
    }

    /// Solve with the same factors, permuting the RHS into pivot order.
    pub fn solve(&self, rhs: &DenseMatrix<u64>) -> ResidueResult<Option<DenseMatrix<u64>>> {
        self.solve_metered(rhs, &mut CancelOnly)
    }

    pub fn solve_metered(
        &self,
        rhs: &DenseMatrix<u64>,
        meter: &mut impl WorkMeter,
    ) -> ResidueResult<Option<DenseMatrix<u64>>> {
        checkpoint(meter, 1)?;
        if self.nrows != self.stride || self.rank() != self.nrows || rhs.rows() != self.nrows {
            return Ok(None);
        }
        let mut entries = Vec::with_capacity(rhs.as_slice().len());
        for &i in &self.rows {
            checkpoint(meter, rhs.cols())?;
            entries.extend_from_slice(&rhs.as_slice()[i * rhs.cols()..(i + 1) * rhs.cols()]);
        }
        normalize(&mut entries, self.field, meter)?;
        self.trsm(Triangle::Lower, 0..self.rank(), &mut entries, meter)?;
        self.trsm(Triangle::UnitUpper, 0..self.rank(), &mut entries, meter)?;
        Ok(Some(DenseMatrix::new(rhs.rows(), rhs.cols(), entries)?))
    }

    pub fn into_rref(self) -> ResidueResult<ExactFieldRref<u64>> {
        self.into_rref_metered(&mut CancelOnly)
    }

    pub fn into_rref_metered(
        mut self,
        meter: &mut impl WorkMeter,
    ) -> ResidueResult<ExactFieldRref<u64>> {
        checkpoint(meter, 1)?;
        if !self.entries.is_empty() {
            self.reduce_free_columns(meter)?;
        }
        let matrix = DenseMatrix::new(self.nrows, self.stride, self.entries)?;
        Ok(ExactFieldRref {
            matrix,
            pivots: self.pivots,
        })
    }

    // Panels already solved L. Pack only the nonpivot columns for the U
    // solve; lower, unpivoted rows may still carry inconsistent RHS data.
    fn reduce_free_columns(&mut self, meter: &mut impl WorkMeter) -> Result<(), Cancelled> {
        let free = super::free_columns(&self.pivots, self.stride);
        let mut values = self.solve_free(&free, meter)?.into_iter();
        for (i, row) in self.entries.chunks_exact_mut(self.stride).enumerate() {
            checkpoint(meter, self.stride)?;
            if let Some(&pivot) = self.pivots.get(i) {
                row.fill(0);
                row[pivot] = 1;
                for &j in &free {
                    row[j] = values.next().expect("packed free column");
                }
            } else {
                for &j in &self.pivots {
                    row[j] = 0;
                }
                for &j in &free {
                    row[j] = self.field.normalize(row[j]);
                }
            }
        }
        Ok(())
    }

    fn from_matrix(a: &DenseMatrix<u64>, field: Zp64) -> ResidueResult<Self> {
        Self::compute_residues(a.as_slice(), a.rows(), a.cols(), field)
    }

    pub fn full_column_rank(&self) -> bool {
        self.pivots.len() == self.stride
    }

    pub(super) fn pivot_system(
        &self,
        matrix: &DenseMatrix<BigInt>,
        free: &[usize],
    ) -> (DenseMatrix<BigInt>, DenseMatrix<BigInt>) {
        let extract = |columns: &[usize]| {
            DenseMatrix::from_fn(self.pivots.len(), columns.len(), |i, j| {
                matrix[(self.rows[i], columns[j])].clone()
            })
            .expect("submatrix")
        };
        (extract(&self.pivots), extract(free))
    }

    pub(super) fn compute(a: &DenseMatrix<BigInt>, field: Zp64) -> Result<Self, Cancelled> {
        check_cancelled()?;
        let n = a.cols();
        let mut entries = Vec::with_capacity(a.as_slice().len());
        for row in a.as_slice().chunks(n.max(1)) {
            check_cancelled()?;
            entries.extend(row.iter().map(|x| field.reduce_bigint(x)));
        }
        Self::factor(entries, a.rows(), n, n, field, &mut CancelOnly)
    }

    fn factor(
        entries: Vec<u64>,
        rows: usize,
        n: usize,
        pivot_cols: usize,
        field: Zp64,
        meter: &mut impl WorkMeter,
    ) -> Result<Self, Cancelled> {
        let mut lu = Self {
            pivots: Vec::new(),
            rows: if n == 0 {
                Vec::new()
            } else {
                (0..rows).collect()
            },
            nrows: rows,
            determinant: 1,
            entries,
            stride: n,
            field,
        };
        lu.pluq(0..pivot_cols, meter)?;
        lu.update_panel(0, pivot_cols..n, meter)?;
        if lu.rank() != n {
            lu.determinant = 0;
        }
        Ok(lu)
    }

    // When solving against a pivot minor the selected rows are *already*
    // in factor order. Otherwise the identity must receive the row swaps.
    pub(super) fn inverse(&self, order: RowOrder) -> Result<Vec<u64>, Cancelled> {
        let rank = self.pivots.len();
        let mut rhs = vec![0; rank * rank];
        for i in 0..rank {
            let j = match order {
                RowOrder::Original => self.rows[i],
                RowOrder::Pivot => i,
            };
            rhs[i * rank + j] = 1;
        }
        self.trsm(Triangle::Lower, 0..rank, &mut rhs, &mut CancelOnly)?;
        self.trsm(Triangle::UnitUpper, 0..rank, &mut rhs, &mut CancelOnly)?;
        Ok(rhs)
    }

    fn trsm(
        &self,
        triangle: Triangle,
        rows: Range<usize>,
        x: &mut [u64],
        meter: &mut impl WorkMeter,
    ) -> Result<(), Cancelled> {
        if x.is_empty() {
            return Ok(());
        }
        if rows.len() <= TRSM_LEAF {
            return self.triangular_leaf(triangle, rows, x, meter);
        }
        let mid = rows.start + rows.len() / 2;
        let (top, bottom) = (rows.start..mid, mid..rows.end);
        let (head, tail) = x.split_at_mut(top.len() * (x.len() / rows.len()));
        let (first, second, solved, pending) = match triangle {
            Triangle::Lower => (top, bottom, head, tail),
            Triangle::UnitUpper => (bottom, top, tail, head),
        };
        self.trsm(triangle, first.clone(), solved, meter)?;
        let update = self.off_diagonal_product(second.clone(), first, solved, meter)?;
        checkpoint(meter, update.len())?;
        match triangle {
            Triangle::Lower => self.field.vec_add_mod(pending, &update),
            Triangle::UnitUpper => self.field.vec_sub_mod(pending, &update),
        }
        self.trsm(triangle, second, pending, meter)
    }

    fn triangular_leaf(
        &self,
        triangle: Triangle,
        rows: Range<usize>,
        x: &mut [u64],
        meter: &mut impl WorkMeter,
    ) -> Result<(), Cancelled> {
        let width = x.len() / rows.len();

        let lazy = self.field.products_fit_word(rows.len());
        for step in 0..rows.len() {
            checkpoint(meter, (step + 1) * width)?;
            let i = match triangle {
                Triangle::Lower => rows.start + step,
                Triangle::UnitUpper => rows.end - 1 - step,
            };
            let factors = &self.entries[i * self.stride..];
            let (before, rest) = x.split_at_mut((i - rows.start) * width);
            let (row, after) = rest.split_at_mut(width);
            let (solved, pivots) = match triangle {
                Triangle::Lower => (before, &self.pivots[rows.start..i]),
                Triangle::UnitUpper => (after, &self.pivots[i + 1..rows.end]),
            };
            for (known, &pivot) in solved.chunks_exact(width).zip(pivots) {
                let coefficient = factors[pivot];
                if coefficient == 0 {
                    continue;
                }
                let multiplier = match triangle {
                    Triangle::Lower => coefficient,
                    Triangle::UnitUpper => self.field.neg(coefficient),
                };
                if lazy {
                    self.field.vec_accumulate_word(row, known, multiplier);
                } else {
                    self.field.vec_fma_mod(row, known, multiplier);
                }
            }
            if lazy {
                for v in &mut *row {
                    *v = self.field.normalize(*v);
                }
            }
            if matches!(triangle, Triangle::Lower) {
                self.field.vec_mul_scalar_mod(row, factors[self.pivots[i]]);
            }
        }
        Ok(())
    }

    // The global pivot list acts as Q. Gather only the off-diagonal block
    // being multiplied; skipped columns never enter the triangular system.
    fn off_diagonal_product(
        &self,
        target: Range<usize>,
        solved: Range<usize>,
        rhs: &[u64],
        meter: &mut impl WorkMeter,
    ) -> Result<Vec<u64>, Cancelled> {
        let cols = &self.pivots[solved];
        let mut factors = Vec::with_capacity(target.len() * cols.len());
        for i in target {
            checkpoint(meter, cols.len())?;
            let row = &self.entries[i * self.stride..];
            factors.extend(cols.iter().map(|&j| row[j]));
        }
        gemm::product(&factors, rhs, cols.len(), self.field, meter)
    }

    fn pluq(&mut self, cols: Range<usize>, meter: &mut impl WorkMeter) -> Result<(), Cancelled> {
        let first = self.rank();
        if first == self.nrows || cols.is_empty() {
            return Ok(());
        }
        if cols.len().min(self.nrows - first) <= PANEL {
            return self.panel(cols, meter);
        }
        // Splitting by columns lets a deficient left half contribute exactly
        // its true rank. Leaf row swaps permute the *entire* packed matrix.
        let mid = cols.start + cols.len() / 2;
        self.pluq(cols.start..mid, meter)?;
        self.update_panel(first, mid..cols.end, meter)?;
        self.pluq(mid..cols.end, meter)
    }

    // Solve L11 U12 = A12 and add (-L21) U12 to the trailing submatrix.
    fn update_panel(
        &mut self,
        first: usize,
        cols: Range<usize>,
        meter: &mut impl WorkMeter,
    ) -> Result<(), Cancelled> {
        let rank = self.rank();
        if first == rank || cols.is_empty() {
            return Ok(());
        }
        let mut upper = Vec::with_capacity((rank - first) * cols.len());
        for row in self.entries[first * self.stride..rank * self.stride].chunks_exact(self.stride) {
            checkpoint(meter, cols.len())?;
            upper.extend_from_slice(&row[cols.clone()]);
        }
        self.trsm(Triangle::Lower, first..rank, &mut upper, meter)?;
        let rows =
            self.entries[first * self.stride..rank * self.stride].chunks_exact_mut(self.stride);
        for (row, solved) in rows.zip(upper.chunks_exact(cols.len())) {
            row[cols.clone()].copy_from_slice(solved);
        }
        if rank < self.nrows {
            let update = self.off_diagonal_product(rank..self.nrows, first..rank, &upper, meter)?;
            let rows = self.entries[rank * self.stride..].chunks_exact_mut(self.stride);
            for (row, delta) in rows.zip(update.chunks_exact(cols.len())) {
                checkpoint(meter, cols.len())?;
                self.field.vec_add_mod(&mut row[cols.clone()], delta);
            }
        }
        Ok(())
    }

    fn solve_free(
        &self,
        free: &[usize],
        meter: &mut impl WorkMeter,
    ) -> Result<Vec<u64>, Cancelled> {
        let mut rhs = Vec::with_capacity(self.rank() * free.len());
        for row in self.entries.chunks_exact(self.stride).take(self.rank()) {
            checkpoint(meter, free.len())?;
            rhs.extend(free.iter().map(|&j| self.field.normalize(row[j])));
        }
        self.trsm(Triangle::UnitUpper, 0..self.rank(), &mut rhs, meter)?;
        Ok(rhs)
    }

    fn panel(&mut self, cols: Range<usize>, meter: &mut impl WorkMeter) -> Result<(), Cancelled> {
        let n = self.stride;

        let end = cols.end;
        let lazy = self
            .field
            .products_fit_word(cols.len().min(self.nrows - self.rank()));
        for col in cols {
            let rank = self.rank();
            if rank == self.nrows {
                break;
            }
            checkpoint(meter, self.nrows - rank)?;
            let tail = &mut self.entries[rank * n..];
            let Some(pivot) = tail
                .chunks_exact(n)
                .position(|row| self.field.normalize(row[col]) != 0)
            else {
                continue;
            };
            let (top, below) = tail.split_at_mut(n);
            if pivot != 0 {
                checkpoint(meter, n)?;
                top.swap_with_slice(&mut below[(pivot - 1) * n..pivot * n]);
                self.rows.swap(rank, rank + pivot);
                self.determinant = self.field.neg(self.determinant);
            }
            checkpoint(meter, end - col)?;
            let lead = self.field.normalize(top[col]);
            let inverse = self.field.inv(lead).expect("nonzero pivot");
            self.determinant = self.field.mul(self.determinant, lead);
            top[col] = inverse;
            let right = &mut top[col + 1..end];
            if lazy {
                for v in &mut *right {
                    *v = self.field.mul(self.field.normalize(*v), inverse);
                }
            } else {
                self.field.vec_mul_scalar_mod(right, inverse);
            }
            for row in below.chunks_exact_mut(n) {
                checkpoint(meter, end - col)?;
                let neg = self.field.neg(self.field.normalize(row[col]));
                row[col] = neg;
                if neg == 0 {
                    continue;
                }
                let dst = &mut row[col + 1..end];
                if lazy {
                    self.field.vec_accumulate_word(dst, right, neg);
                } else {
                    self.field.vec_fma_mod(dst, right, neg);
                }
            }
            self.pivots.push(col);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{LARGE, residues};
    use super::*;

    fn naive(a: &DenseMatrix<u64>, f: Zp64) -> (u64, Vec<usize>) {
        let n = a.rows();
        let mut data = a.as_slice().to_vec();
        let mut rows: Vec<_> = (0..n).collect();
        let mut det = 1;
        for i in 0..n {
            let Some(p) = (i..n).find(|&j| data[j * n + i] != 0) else {
                return (0, rows);
            };
            if p != i {
                rows.swap(i, p);
                for j in i..n {
                    data.swap(i * n + j, p * n + j);
                }
                det = f.neg(det);
            }
            let (top, below) = data[i * n..].split_at_mut(n);
            det = f.mul(det, top[i]);
            let inv = f.inv(top[i]).unwrap();
            for row in below.chunks_exact_mut(n) {
                let factor = f.mul(row[i], inv);
                for (value, &x) in row[i + 1..].iter_mut().zip(&top[i + 1..]) {
                    *value = f.sub(*value, f.mul(factor, x));
                }
            }
        }
        (det, rows)
    }

    #[test]
    fn rank_deficient_panel_swaps_preserve_both_permutations_and_schur_work() {
        let f = Zp64::new(LARGE).unwrap();
        let (m, n) = (137, 175);
        let mut a = residues(m, n, f, 90);
        for i in 0..m {
            for j in 0..n {
                if i < 10 || j % 3 == 0 {
                    a[(i, j)] = 0;
                }
            }
        }
        let mut work = 0;
        let image = Echelon::compute_residues_metered(a.as_slice(), m, n, f, &mut |units| {
            work += units;
            Ok(())
        })
        .unwrap();
        assert!(work > m * n * 25);
        let cols = (0..n).filter(|j| j % 3 != 0).collect::<Vec<_>>();
        assert_eq!(image.pivot_columns(), cols);
        assert_eq!(
            image.pivot_rows(),
            (10..10 + cols.len()).collect::<Vec<_>>()
        );
        let reduced = image.into_rref().unwrap();
        assert_eq!(
            reduced.matrix,
            DenseMatrix::from_fn(m, n, |i, j| u64::from(cols.get(i) == Some(&j))).unwrap()
        );
    }

    #[test]
    #[ignore = "release PLUQ benchmark: --release pluq_scaling -- --ignored --nocapture"]
    fn pluq_scaling() {
        use std::{hint::black_box, time::Instant};
        for p in [16_777_213, LARGE] {
            let f = Zp64::new(p).unwrap();
            for n in [64, 128, 256, 257, 512] {
                let a = residues(n, n, f, 209);
                let start = Instant::now();
                let (det, rows) = black_box(naive(&a, f));
                let reference = start.elapsed().as_micros();
                let lu = Echelon::from_matrix(&a, f).unwrap();
                assert_ne!(det, 0);
                assert_eq!(lu.determinant(), Some(det));
                assert_eq!(lu.pivot_rows(), rows);
                assert!(lu.full_column_rank());
                let mut samples = [[0; 2]; 3];
                for (trial, times) in samples.iter_mut().enumerate() {
                    let a = residues(n, n, f, 210 + trial as u64);
                    let mut check = None;
                    for i in 0..2 {
                        let mode = (trial + i) % 2;
                        let start = Instant::now();
                        let image = if mode == 0 {
                            let mut lu = Echelon {
                                pivots: Vec::new(),
                                rows: (0..n).collect(),
                                nrows: n,
                                determinant: 1,
                                entries: a.as_slice().to_vec(),
                                stride: n,
                                field: f,
                            };
                            normalize(&mut lu.entries, f, &mut CancelOnly).unwrap();
                            lu.panel(0..n, &mut CancelOnly).unwrap();
                            lu
                        } else {
                            Echelon::from_matrix(&a, f).unwrap()
                        };
                        let image = black_box(image);
                        times[mode] = start.elapsed().as_micros();
                        if let Some(other) = &check {
                            assert_eq!(other, &image.entries);
                        } else {
                            check = Some(image.entries);
                        }
                    }
                }
                eprintln!("pluq p={p} n={n} naive={reference} [panel,auto] us: {samples:?}");
            }
        }
    }
}
