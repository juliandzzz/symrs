use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_traits::{One, Signed, Zero};
use rayon::prelude::*;

use super::{
    SymbolicExprMatrix, SymbolicMatrixError, SymbolicMatrixLimits, SymbolicMatrixResource,
    check_expression, extend_conditions, is_algebraic_zero, resource_limit, union_conditions,
};
use crate::Expr;

impl SymbolicExprMatrix {
    pub(super) fn shift_by(
        &self,
        root: &Expr,
        limits: SymbolicMatrixLimits,
    ) -> Result<Self, SymbolicMatrixError> {
        let offset = Expr::mul([Expr::integer(-1), root.clone()]);
        let diagonal = (0..self.rows).map(|row| (row, row, offset.clone()));
        let shift = Self::from_triplets_with_limits(self.rows, self.columns, diagonal, limits)?;
        self.add_with_limits(&shift, limits)
    }

    /// Adds matrices with equal shape using exact Expr addition.
    pub fn add(&self, other: &Self) -> Result<Self, SymbolicMatrixError> {
        self.add_with_limits(other, SymbolicMatrixLimits::default())
    }

    /// Adds matrices under caller-selected storage and scalar-operation limits.
    pub fn add_with_limits(
        &self,
        other: &Self,
        limits: SymbolicMatrixLimits,
    ) -> Result<Self, SymbolicMatrixError> {
        self.ensure_limits(limits)?;
        other.ensure_limits(limits)?;
        if self.shape() != other.shape() {
            return Err(SymbolicMatrixError::ShapeMismatch {
                left_rows: self.rows,
                left_columns: self.columns,
                right_rows: other.rows,
                right_columns: other.columns,
            });
        }
        let mut result = Self::zeros_with_limits(self.rows, self.columns, limits)?;
        result.domain_conditions =
            union_conditions(&self.domain_conditions, &other.domain_conditions, limits)?;
        let mut work = ScalarWork::new(limits);
        for row in 0..self.rows {
            for (column, left) in &self.entries[row] {
                let value = if let Some(right) = other.entries[row].get(column) {
                    work.add(left, right)?
                } else {
                    left.clone()
                };
                result.set_entry(row, *column, value, limits)?;
            }
            for (column, right) in &other.entries[row] {
                if !self.entries[row].contains_key(column) {
                    result.set_entry(row, *column, right.clone(), limits)?;
                }
            }
        }
        Ok(result)
    }

    /// Multiplies compatible matrices using exact Expr operations.
    pub fn mul(&self, other: &Self) -> Result<Self, SymbolicMatrixError> {
        self.mul_with_limits(other, SymbolicMatrixLimits::default())
    }

    /// Multiplies matrices under caller-selected storage and work limits.
    pub fn mul_with_limits(
        &self,
        other: &Self,
        limits: SymbolicMatrixLimits,
    ) -> Result<Self, SymbolicMatrixError> {
        self.ensure_limits(limits)?;
        other.ensure_limits(limits)?;
        if self.columns != other.rows {
            return Err(SymbolicMatrixError::MultiplicationShapeMismatch {
                left_rows: self.rows,
                left_columns: self.columns,
                right_rows: other.rows,
                right_columns: other.columns,
            });
        }
        let mut work = ScalarWork::new(limits);
        self.multiply_internal(other, limits, &mut work)
    }

    /// Raises a square matrix to a nonnegative exact integer power.
    ///
    /// Negative powers are unsupported because this slice does not define a
    /// general symbolic inverse.
    pub fn pow(&self, exponent: impl Into<BigInt>) -> Result<Self, SymbolicMatrixError> {
        self.pow_with_limits(exponent, SymbolicMatrixLimits::default())
    }

    /// Raises a square matrix to a nonnegative integer under caller limits.
    pub fn pow_with_limits(
        &self,
        exponent: impl Into<BigInt>,
        limits: SymbolicMatrixLimits,
    ) -> Result<Self, SymbolicMatrixError> {
        self.ensure_limits(limits)?;
        self.ensure_square()?;
        let mut exponent = exponent.into();
        if exponent.is_negative() {
            return Err(SymbolicMatrixError::NegativeExponent);
        }
        if exponent.bits() > limits.max_exponent_bits {
            return Err(resource_limit(
                SymbolicMatrixResource::ExponentBits,
                limits.max_exponent_bits as usize,
            ));
        }
        let mut result = Self::identity_with_limits(self.rows, limits)?;
        result.domain_conditions = self.domain_conditions.clone();
        let mut base = self.clone();
        let two = BigInt::from(2u8);
        let mut work = ScalarWork::new(limits);
        while !exponent.is_zero() {
            if (&exponent % &two).is_one() {
                result = result.multiply_internal(&base, limits, &mut work)?;
            }
            exponent >>= 1usize;
            if !exponent.is_zero() {
                base = base.multiply_internal(&base, limits, &mut work)?;
            }
        }
        Ok(result)
    }

    /// Transposes this matrix without changing its exact entries or restrictions.
    pub fn transpose(&self) -> Result<Self, SymbolicMatrixError> {
        self.transpose_with_limits(SymbolicMatrixLimits::default())
    }

    /// Transposes under caller-selected shape and entry limits.
    pub fn transpose_with_limits(
        &self,
        limits: SymbolicMatrixLimits,
    ) -> Result<Self, SymbolicMatrixError> {
        self.ensure_limits(limits)?;
        let mut result = Self::zeros_with_limits(self.columns, self.rows, limits)?;
        result.domain_conditions = self.domain_conditions.clone();
        for (row, column, value) in self.iter_stored() {
            result.set_entry(column, row, value.clone(), limits)?;
        }
        Ok(result)
    }

    /// Transforms stored entries and the matrix-wide guards, keeping the shape.
    /// The scalar transform must preserve algebraic zero.
    pub fn try_map_entries(
        &self,
        mut transform: impl FnMut(&Expr) -> Result<Expr, SymbolicMatrixError>,
    ) -> Result<Self, SymbolicMatrixError> {
        let limits = SymbolicMatrixLimits::default();
        self.ensure_limits(limits)?;
        let mut result = Self::zeros_with_limits(self.rows, self.columns, limits)?;
        let mut conditions = BTreeSet::new();
        if !self.domain_conditions.is_empty() {
            let guarded_zero =
                Expr::integer(0).with_conditions(self.domain_conditions.iter().cloned());
            let transformed = transform(&guarded_zero)?;
            extend_conditions(&mut conditions, transformed.domain_conditions(), limits)?;
        }
        for (row, column, value) in self.iter_stored() {
            let transformed = transform(value)?;
            extend_conditions(&mut conditions, transformed.domain_conditions(), limits)?;
            result.set_entry(row, column, transformed, limits)?;
        }
        result.domain_conditions = conditions.into_iter().collect();
        Ok(result)
    }

    /// Sums the diagonal of a square matrix, retaining the matrix domain.
    pub fn trace(&self) -> Result<Expr, SymbolicMatrixError> {
        self.trace_with_limits(SymbolicMatrixLimits::default())
    }

    /// Computes the trace under caller-selected scalar and shape limits.
    pub fn trace_with_limits(
        &self,
        limits: SymbolicMatrixLimits,
    ) -> Result<Expr, SymbolicMatrixError> {
        self.ensure_square()?;
        self.ensure_limits(limits)?;
        let mut work = ScalarWork::new(limits);
        let mut diagonal = (0..self.rows).filter_map(|row| self.get(row, row));
        let mut sum = diagonal.next().cloned().unwrap_or_else(|| Expr::integer(0));
        for entry in diagonal {
            sum = work.add(&sum, entry)?;
        }
        let sum = sum.with_conditions(self.domain_conditions.iter().cloned());
        check_expression(&sum, limits)?;
        Ok(sum)
    }

    fn multiply_internal(
        &self,
        other: &Self,
        limits: SymbolicMatrixLimits,
        work: &mut ScalarWork,
    ) -> Result<Self, SymbolicMatrixError> {
        let mut result = Self::zeros_with_limits(self.rows, other.columns, limits)?;
        result.domain_conditions =
            union_conditions(&self.domain_conditions, &other.domain_conditions, limits)?;
        if self.rows >= 2 {
            let (products, peak_entries) =
                self.entries
                    .iter()
                    .fold((0usize, 0usize), |(work, entries), row| {
                        let products = row.keys().fold(0usize, |total, inner| {
                            total.saturating_add(other.entries[*inner].len())
                        });
                        (
                            work.saturating_add(products),
                            entries.saturating_add(other.columns.min(products)),
                        )
                    });
            // Parallel workers may use only independently bounded rows. Keep the
            // serial path for tight limits where cancellation determines success.
            if products >= 4_096
                && products <= (limits.max_scalar_operations - work.operations) / 2
                && peak_entries <= limits.max_nonzero_entries
            {
                let rows = self
                    .entries
                    .par_iter()
                    .map(|row| {
                        let mut local = ScalarWork::new(limits);
                        let row = multiply_row(
                            row,
                            &other.entries,
                            &mut local,
                            limits.max_nonzero_entries,
                        )?;
                        Ok((row, local.operations))
                    })
                    .collect::<Vec<Result<_, SymbolicMatrixError>>>();
                for (destination, row) in result.entries.iter_mut().zip(rows) {
                    let (row, operations) = row?;
                    work.operations += operations;
                    result.stored_entries += row.len();
                    *destination = row;
                }
                return Ok(result);
            }
        }
        for (destination, row) in result.entries.iter_mut().zip(&self.entries) {
            *destination = multiply_row(
                row,
                &other.entries,
                work,
                limits.max_nonzero_entries - result.stored_entries,
            )?;
            result.stored_entries += destination.len();
        }
        Ok(result)
    }
}

fn multiply_row(
    row: &BTreeMap<usize, Expr>,
    other: &[BTreeMap<usize, Expr>],
    work: &mut ScalarWork,
    available_entries: usize,
) -> Result<BTreeMap<usize, Expr>, SymbolicMatrixError> {
    let mut accumulated = BTreeMap::<usize, Expr>::new();
    for (inner, left) in row {
        for (column, right) in &other[*inner] {
            let product = work.mul(left, right)?;
            let previous = accumulated.get(column);
            let value = if let Some(previous) = previous {
                work.add(previous, &product)?
            } else {
                product
            };
            if is_algebraic_zero(&value) {
                accumulated.remove(column);
            } else {
                if previous.is_none() && accumulated.len() == available_entries {
                    return Err(resource_limit(
                        SymbolicMatrixResource::MatrixEntries,
                        work.limits.max_nonzero_entries,
                    ));
                }
                accumulated.insert(*column, value);
            }
        }
    }
    Ok(accumulated)
}

pub(super) struct ScalarWork {
    limits: SymbolicMatrixLimits,
    operations: usize,
}

impl ScalarWork {
    pub(super) fn new(limits: SymbolicMatrixLimits) -> Self {
        Self {
            limits,
            operations: 0,
        }
    }

    fn charge(&mut self) -> Result<(), SymbolicMatrixError> {
        if self.operations >= self.limits.max_scalar_operations {
            return Err(resource_limit(
                SymbolicMatrixResource::ScalarOperations,
                self.limits.max_scalar_operations,
            ));
        }
        self.operations += 1;
        Ok(())
    }

    pub(super) fn add(&mut self, left: &Expr, right: &Expr) -> Result<Expr, SymbolicMatrixError> {
        self.charge()?;
        let value = Expr::add([left.clone(), right.clone()]);
        check_expression(&value, self.limits)?;
        Ok(value)
    }

    fn mul(&mut self, left: &Expr, right: &Expr) -> Result<Expr, SymbolicMatrixError> {
        self.charge()?;
        let value = Expr::mul([left.clone(), right.clone()]);
        check_expression(&value, self.limits)?;
        Ok(value)
    }
}
