use std::cmp::Ordering;
use std::ops::AddAssign;

use super::DenseMatrix;
use super::limits::{NormalFormError, NormalFormLimits};

/// The Hermite matrix and its unimodular basis transform, in that order.
pub type HermiteForm<T> = (DenseMatrix<T>, DenseMatrix<T>);

/// The Smith matrix and its left and right unimodular transforms, in that order.
pub type SmithForm<T> = (DenseMatrix<T>, DenseMatrix<T>, DenseMatrix<T>);

#[derive(Clone, Copy)]
pub(super) enum Quotient {
    Small,
    Canonical,
}

pub(super) trait Euclidean: Clone + Default + for<'a> AddAssign<&'a Self> {
    fn one() -> Self;
    fn is_zero(&self) -> bool;
    fn size_cmp(&self, other: &Self) -> Ordering;
    fn quotient(&self, divisor: &Self, kind: Quotient) -> Self;
    fn is_multiple_of(&self, divisor: &Self) -> bool;
    fn normalizing_unit(&self) -> Option<Self>;
    fn product(&self, other: &Self) -> Self;
    fn negated(&self) -> Self;
    fn check(&self, limits: NormalFormLimits) -> Result<(), NormalFormError>;
}

#[derive(Clone, Copy)]
enum Mode {
    Hermite(Axis),
    Smith,
    SmithInverse,
}

pub(super) struct Reduction<T> {
    matrix: DenseMatrix<T>,
    left: DenseMatrix<T>,
    right: Option<DenseMatrix<T>>,
    inverse_left: bool,
    limits: NormalFormLimits,
    operations: usize,
}

impl<T: Euclidean> Reduction<T> {
    pub(super) fn hermite(
        input: &DenseMatrix<T>,
        limits: NormalFormLimits,
        axis: Axis,
    ) -> Result<HermiteForm<T>, NormalFormError> {
        let mut reduction = Self::new(input, limits, Mode::Hermite(axis))?;
        let mut pivots = Vec::new();
        // Fully reduce the processed row lattice after each insertion to control swell,
        // instead of letting large residues propagate through later rows.
        for row in 0..reduction.matrix.rows() {
            symrs_core::check_cancelled()?;
            reduction.insert_hermite_row(row, &mut pivots)?;
        }
        let Self { matrix, left, .. } = reduction;
        Ok(match axis {
            Axis::Rows => (matrix, left),
            Axis::Columns => (matrix.transpose(), left.transpose()),
        })
    }

    pub(super) fn smith(
        input: &DenseMatrix<T>,
        limits: NormalFormLimits,
    ) -> Result<SmithForm<T>, NormalFormError> {
        let mut reduction = Self::new(input, limits, Mode::Smith)?;
        reduction.reduce_smith()?;
        let Self {
            matrix,
            left,
            right,
            ..
        } = reduction;
        Ok((matrix, left, right.expect("right transform tracked")))
    }

    pub(super) fn smith_with_inverse(
        input: &DenseMatrix<T>,
        limits: NormalFormLimits,
    ) -> Result<(DenseMatrix<T>, DenseMatrix<T>), NormalFormError> {
        let mut reduction = Self::new(input, limits, Mode::SmithInverse)?;
        reduction.reduce_smith()?;
        Ok((reduction.matrix, reduction.left))
    }

    fn new(
        input: &DenseMatrix<T>,
        limits: NormalFormLimits,
        mode: Mode,
    ) -> Result<Self, NormalFormError> {
        symrs_core::check_cancelled()?;
        let transpose = matches!(mode, Mode::Hermite(Axis::Columns));
        let (rows, cols) = if transpose {
            (input.cols(), input.rows())
        } else {
            (input.rows(), input.cols())
        };
        limits.check_shape(rows, cols)?;
        limits.check_shape(rows, rows)?;
        let track_right = matches!(mode, Mode::Smith);
        if track_right {
            limits.check_shape(cols, cols)?;
        }
        for entry in input.as_slice() {
            symrs_core::check_cancelled()?;
            entry.check(limits)?;
        }
        if rows != 0 || (track_right && cols != 0) {
            T::one().check(limits)?;
        }
        let left = identity(rows)?;
        let right = if track_right {
            Some(identity(cols)?)
        } else {
            None
        };
        Ok(Self {
            matrix: if transpose {
                input.transpose()
            } else {
                input.clone()
            },
            left,
            right,
            inverse_left: matches!(mode, Mode::SmithInverse),
            limits,
            operations: 0,
        })
    }

    fn insert_hermite_row(
        &mut self,
        row: usize,
        pivots: &mut Vec<usize>,
    ) -> Result<(), NormalFormError> {
        let mut dirty = pivots.len();
        let mut col = 0;
        let mut slot = 0;
        while let Some(&pivot_col) = pivots.get(slot) {
            if (col..pivot_col).any(|c| !self.matrix[(row, c)].is_zero()) {
                break;
            }
            let mut changed = false;
            while !self.matrix[(row, pivot_col)].is_zero() {
                self.reduce_row(row, slot, pivot_col, Quotient::Small)?;
                if !self.matrix[(row, pivot_col)].is_zero() {
                    self.swap_rows(row, slot)?;
                    changed = true;
                }
            }
            if changed {
                self.normalize_row(slot, pivot_col)?;
                dirty = dirty.min(slot);
            }
            col = pivot_col + 1;
            slot += 1;
        }
        if let Some(col) = (col..self.matrix.cols()).find(|&c| !self.matrix[(row, c)].is_zero()) {
            self.swap_rows(row, pivots.len())?;
            for index in (slot..pivots.len()).rev() {
                self.swap_rows(index + 1, index)?;
            }
            self.normalize_row(slot, col)?;
            pivots.insert(slot, col);
            dirty = dirty.min(slot);
        }
        for (pivot, &col) in pivots.iter().enumerate().skip(dirty) {
            for above in 0..pivot {
                self.reduce_row(above, pivot, col, Quotient::Canonical)?;
            }
        }
        Ok(())
    }

    fn reduce_smith(&mut self) -> Result<(), NormalFormError> {
        for k in 0..self.matrix.rows().min(self.matrix.cols()) {
            symrs_core::check_cancelled()?;
            let Some((row, col)) = self.smith_pivot(k) else {
                break;
            };
            self.swap_rows(row, k)?;
            self.swap_cols(col, k)?;
            loop {
                self.clear_smith_cross(k)?;
                let Some(row) = self.first_nonmultiple(k) else {
                    break;
                };
                // Bringing a nonmultiple into the pivot row forces a strict Euclidean descent.
                self.add_row(k, row, &T::one())?;
            }
            self.normalize_row(k, k)?;
        }
        Ok(())
    }

    fn smith_pivot(&self, k: usize) -> Option<(usize, usize)> {
        (k..self.matrix.rows())
            .flat_map(|row| (k..self.matrix.cols()).map(move |col| (row, col)))
            .filter(|&position| !self.matrix[position].is_zero())
            .min_by(|&a, &b| self.matrix[a].size_cmp(&self.matrix[b]))
    }

    fn clear_smith_cross(&mut self, k: usize) -> Result<(), NormalFormError> {
        'reduce: loop {
            symrs_core::check_cancelled()?;
            for row in k + 1..self.matrix.rows() {
                self.reduce_row(row, k, k, Quotient::Small)?;
                if !self.matrix[(row, k)].is_zero() {
                    self.swap_rows(row, k)?;
                    continue 'reduce;
                }
            }
            for col in k + 1..self.matrix.cols() {
                let entry = &self.matrix[(k, col)];
                if !entry.is_zero() {
                    let factor = entry
                        .quotient(&self.matrix[(k, k)], Quotient::Small)
                        .negated();
                    self.add_col(col, k, &factor)?;
                    if !self.matrix[(k, col)].is_zero() {
                        self.swap_cols(col, k)?;
                        continue 'reduce;
                    }
                }
            }
            return Ok(());
        }
    }

    fn first_nonmultiple(&self, k: usize) -> Option<usize> {
        let pivot = &self.matrix[(k, k)];
        (k + 1..self.matrix.rows()).find(|&row| {
            (k + 1..self.matrix.cols()).any(|col| !self.matrix[(row, col)].is_multiple_of(pivot))
        })
    }

    fn reduce_row(
        &mut self,
        target: usize,
        source: usize,
        col: usize,
        kind: Quotient,
    ) -> Result<(), NormalFormError> {
        let entry = &self.matrix[(target, col)];
        if !entry.is_zero() {
            let factor = entry.quotient(&self.matrix[(source, col)], kind).negated();
            self.add_row(target, source, &factor)?;
        }
        Ok(())
    }

    fn swap_rows(&mut self, a: usize, b: usize) -> Result<(), NormalFormError> {
        if a != b {
            self.limits.charge(&mut self.operations)?;
            self.matrix.swap_rows(a, b);
            if self.inverse_left {
                self.left.swap_cols(a, b);
            } else {
                self.left.swap_rows(a, b);
            }
        }
        Ok(())
    }

    fn swap_cols(&mut self, a: usize, b: usize) -> Result<(), NormalFormError> {
        if a != b {
            self.limits.charge(&mut self.operations)?;
            self.matrix.swap_cols(a, b);
            if let Some(right) = &mut self.right {
                right.swap_cols(a, b);
            }
        }
        Ok(())
    }

    fn add_row(&mut self, target: usize, source: usize, factor: &T) -> Result<(), NormalFormError> {
        if !factor.is_zero() {
            self.limits.charge(&mut self.operations)?;
            factor.check(self.limits)?;
            add_line(
                &mut self.matrix,
                target,
                source,
                factor,
                Axis::Rows,
                self.limits,
            )?;
            if self.inverse_left {
                add_line(
                    &mut self.left,
                    source,
                    target,
                    &factor.negated(),
                    Axis::Columns,
                    self.limits,
                )?;
            } else {
                add_line(
                    &mut self.left,
                    target,
                    source,
                    factor,
                    Axis::Rows,
                    self.limits,
                )?;
            }
        }
        Ok(())
    }

    fn add_col(&mut self, target: usize, source: usize, factor: &T) -> Result<(), NormalFormError> {
        if !factor.is_zero() {
            self.limits.charge(&mut self.operations)?;
            factor.check(self.limits)?;
            add_line(
                &mut self.matrix,
                target,
                source,
                factor,
                Axis::Columns,
                self.limits,
            )?;
            if let Some(right) = &mut self.right {
                add_line(right, target, source, factor, Axis::Columns, self.limits)?;
            }
        }
        Ok(())
    }

    fn normalize_row(&mut self, row: usize, col: usize) -> Result<(), NormalFormError> {
        if let Some(unit) = self.matrix[(row, col)].normalizing_unit() {
            self.limits.charge(&mut self.operations)?;
            unit.check(self.limits)?;
            scale_line(&mut self.matrix, row, &unit, Axis::Rows, self.limits)?;
            if self.inverse_left {
                let inverse = T::one().quotient(&unit, Quotient::Small);
                scale_line(&mut self.left, row, &inverse, Axis::Columns, self.limits)?;
            } else {
                scale_line(&mut self.left, row, &unit, Axis::Rows, self.limits)?;
            }
        }
        Ok(())
    }
}

fn identity<T: Euclidean>(n: usize) -> Result<DenseMatrix<T>, NormalFormError> {
    Ok(DenseMatrix::from_fn(n, n, |row, col| {
        if row == col { T::one() } else { T::default() }
    })?)
}

#[derive(Clone, Copy)]
pub(super) enum Axis {
    Rows,
    Columns,
}

impl Axis {
    fn line_len<T>(self, matrix: &DenseMatrix<T>) -> usize {
        match self {
            Self::Rows => matrix.cols(),
            Self::Columns => matrix.rows(),
        }
    }

    fn position(self, line: usize, offset: usize) -> (usize, usize) {
        match self {
            Self::Rows => (line, offset),
            Self::Columns => (offset, line),
        }
    }
}

fn add_line<T: Euclidean>(
    matrix: &mut DenseMatrix<T>,
    target: usize,
    source: usize,
    factor: &T,
    axis: Axis,
    limits: NormalFormLimits,
) -> Result<(), NormalFormError> {
    for offset in 0..axis.line_len(matrix) {
        let from = &matrix[axis.position(source, offset)];
        if !from.is_zero() {
            let delta = from.product(factor);
            let into = &mut matrix[axis.position(target, offset)];
            *into += &delta;
            into.check(limits)?;
        }
    }
    Ok(())
}

fn scale_line<T: Euclidean>(
    matrix: &mut DenseMatrix<T>,
    line: usize,
    factor: &T,
    axis: Axis,
    limits: NormalFormLimits,
) -> Result<(), NormalFormError> {
    for offset in 0..axis.line_len(matrix) {
        let entry = &mut matrix[axis.position(line, offset)];
        if !entry.is_zero() {
            *entry = entry.product(factor);
            entry.check(limits)?;
        }
    }
    Ok(())
}
