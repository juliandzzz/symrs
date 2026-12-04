use std::collections::BTreeSet;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use super::field::{FieldWork, is_constant};
use super::{
    SymbolicExprMatrix, SymbolicMatrixError, SymbolicMatrixLimits, SymbolicMatrixResource,
    check_expression, extend_conditions, resource_limit,
};
use crate::math::primitives::domain_predicates::REAL_POSITIVE_DOMAIN_PREDICATE;
use crate::math::reasoning::domain_reasoning::{DomainImplication, implies_condition};
use crate::{Assumptions, DomainCondition, Expr, Predicate, PredicateDecision, RationalFunction};

impl SymbolicExprMatrix {
    /// Returns `(L, U, permutation)` with `P A = L U` over the rational-function field.
    ///
    /// Row `i` of `P A` is original row `permutation[i]`. For an `m × n` input,
    /// `L` is unit lower triangular of order `m` and `U` is `m × n` in row echelon form.
    /// Both factors carry the conditions on generic pivots used for divisions.
    pub fn lu_decomposition(&self) -> Result<(Self, Self, Vec<usize>), SymbolicMatrixError> {
        let limits = SymbolicMatrixLimits::default();
        check_dense_cells(self.rows, self.rows, limits)?;
        let mut work = FieldWork::new(limits);
        let mut upper = self.dense_field(&mut work, limits)?;
        let mut lower =
            dense_identity(self.rows, RationalFunction::zero(), RationalFunction::one());
        let mut permutation: Vec<_> = (0..self.rows).collect();
        let mut conditions: BTreeSet<_> = self.domain_conditions.iter().cloned().collect();
        let mut target = 0;
        for column in 0..self.columns {
            let Some(pivot) = (target..self.rows)
                .filter(|&row| !upper[row][column].is_zero())
                .min_by_key(|&row| upper[row][column].as_rational().is_none())
            else {
                continue;
            };
            upper.swap(target, pivot);
            permutation.swap(target, pivot);
            if pivot != target {
                let (leading, trailing) = lower.split_at_mut(pivot);
                leading[target][..target].swap_with_slice(&mut trailing[0][..target]);
            }
            let (leading, trailing) = upper.split_at_mut(target + 1);
            let pivot_row = &leading[target];
            if trailing.iter().any(|row| !row[column].is_zero()) {
                if !is_constant(pivot_row[column].numerator()) {
                    let guard = pivot_row[column].numerator().to_expr();
                    check_expression(&guard, limits)?;
                    extend_conditions(&mut conditions, &[DomainCondition::NonZero(guard)], limits)?;
                }
                let inverse = pivot_row[column].reciprocal()?;
                for (offset, row) in trailing.iter_mut().enumerate() {
                    if row[column].is_zero() {
                        continue;
                    }
                    let scale = work.mul(&row[column], &inverse)?;
                    row[column] = RationalFunction::zero();
                    for (entry, pivot_entry) in
                        row[column + 1..].iter_mut().zip(&pivot_row[column + 1..])
                    {
                        if !pivot_entry.is_zero() {
                            let product = work.mul(&scale, pivot_entry)?;
                            *entry = work.add(entry, &product.neg())?;
                        }
                    }
                    lower[target + 1 + offset][target] = scale;
                }
            }
            target += 1;
            if target == self.rows {
                break;
            }
        }
        Ok((
            Self::from_dense_field(self.rows, lower, &conditions, limits)?,
            Self::from_dense_field(self.columns, upper, &conditions, limits)?,
            permutation,
        ))
    }

    /// Returns exact thin `(Q, R)` over the reals with `A = Q R` and `Qᵀ Q = I`.
    ///
    /// `Q` has one column per generic independent input column; `R` is upper
    /// trapezoidal. Entries must be rational functions. Symbolic parameters
    /// are treated as real, and both factors retain the normalization guards.
    pub fn qr_decomposition(&self) -> Result<(Self, Self), SymbolicMatrixError> {
        let limits = SymbolicMatrixLimits::default();
        let mut work = FieldWork::new(limits);
        let dense = self.dense_field(&mut work, limits)?;
        let mut basis = Vec::<OrthogonalColumn>::new();
        let mut q = Vec::new();
        let mut r = Vec::new();
        let mut conditions: BTreeSet<_> = self.domain_conditions.iter().cloned().collect();
        for column in 0..self.columns {
            let mut residual: Vec<_> = dense.iter().map(|row| row[column].clone()).collect();
            for (index, previous) in basis.iter().enumerate() {
                let projection = field_dot(&previous.vector, &residual, &mut work)?;
                if projection.is_zero() {
                    continue;
                }
                let scale = work.mul(&projection, &previous.inverse_squared_norm)?;
                for (value, direction) in residual.iter_mut().zip(&previous.vector) {
                    if !direction.is_zero() {
                        let product = work.mul(&scale, direction)?;
                        *value = work.add(value, &product.neg())?;
                    }
                }
                r.push((
                    index,
                    column,
                    Expr::mul([projection.to_expr()?, previous.inverse_norm.clone()]),
                ));
            }
            if residual.iter().all(RationalFunction::is_zero) {
                continue;
            }
            let squared_norm = field_dot(&residual, &residual, &mut work)?;
            let norm_expr = squared_norm.to_expr()?;
            let inverse_norm = half_power(norm_expr.clone(), -1);
            extend_conditions(&mut conditions, inverse_norm.domain_conditions(), limits)?;
            let index = basis.len();
            for (row, value) in residual.iter().enumerate().filter(|(_, v)| !v.is_zero()) {
                q.push((
                    row,
                    index,
                    Expr::mul([value.to_expr()?, inverse_norm.clone()]),
                ));
            }
            r.push((index, column, half_power(norm_expr, 1)));
            basis.push(OrthogonalColumn {
                vector: residual,
                inverse_squared_norm: squared_norm.reciprocal()?,
                inverse_norm,
            });
        }
        let rank = basis.len();
        Ok((
            Self::from_decomposition_entries(self.rows, rank, q, &conditions, limits)?,
            Self::from_decomposition_entries(rank, self.columns, r, &conditions, limits)?,
        ))
    }

    /// Returns the lower triangular real Cholesky factor `L`, with `A = L Lᵀ`.
    ///
    /// Entries must be rational functions and all Schur pivots must be provably
    /// strictly positive using the matrix domain conditions.
    pub fn cholesky_decomposition(&self) -> Result<Self, SymbolicMatrixError> {
        self.ensure_square()?;
        let limits = SymbolicMatrixLimits::default();
        let mut work = FieldWork::new(limits);
        let mut schur = self.dense_field(&mut work, limits)?;
        for row in 0..self.rows {
            for column in 0..row {
                if !work
                    .add(&schur[row][column], &schur[column][row].neg())?
                    .is_zero()
                {
                    return Err(SymbolicMatrixError::NotSymmetric);
                }
            }
        }
        let mut entries = Vec::new();
        for index in 0..self.rows {
            let pivot = &schur[index][index];
            let pivot_expr = pivot.to_expr()?;
            self.require_positive_pivot(index, &pivot_expr)?;
            let root = half_power(pivot_expr, 1);
            entries.push((index, index, root.clone()));
            let inverse = pivot.reciprocal()?;
            for row in index + 1..self.rows {
                if schur[row][index].is_zero() {
                    continue;
                }
                let scale = work.mul(&schur[row][index], &inverse)?;
                entries.push((row, index, Expr::mul([scale.to_expr()?, root.clone()])));
                for column in index + 1..=row {
                    if !schur[column][index].is_zero() {
                        let product = work.mul(&scale, &schur[column][index])?;
                        schur[row][column] = work.add(&schur[row][column], &product.neg())?;
                    }
                }
            }
        }
        Self::from_decomposition_entries(
            self.rows,
            self.columns,
            entries,
            &self.domain_conditions,
            limits,
        )
    }

    /// Returns `(U, S, V)` with `U A V = S` over the integers.
    ///
    /// `U` and `V` are unimodular; `S` is diagonal with positive nonzero diagonal
    /// entries in divisibility order, followed by zeros.
    pub fn smith_normal_form_int(&self) -> Result<(Self, Self, Self), SymbolicMatrixError> {
        let limits = SymbolicMatrixLimits::default();
        self.ensure_limits(limits)?;
        for (rows, columns) in [
            self.shape(),
            (self.rows, self.rows),
            (self.columns, self.columns),
        ] {
            check_dense_cells(rows, columns, limits)?;
        }
        let mut values = vec![vec![BigInt::zero(); self.columns]; self.rows];
        for (row, column, expr) in self.iter_stored() {
            let integer = expr
                .as_rational()
                .filter(|value| value.is_integer())
                .ok_or(SymbolicMatrixError::NonIntegerEntry { row, column })?;
            values[row][column] = integer.to_integer();
        }
        let mut smith = SmithReduction {
            columns: self.columns,
            values,
            left: dense_identity(self.rows, BigInt::zero(), BigInt::one()),
            right_transposed: dense_identity(self.columns, BigInt::zero(), BigInt::one()),
            remaining: limits.max_scalar_operations,
        };
        for index in 0..self.rows.min(self.columns) {
            if !smith.reduce_pivot(index, limits)? {
                break;
            }
        }
        let make = |rows, columns, values, transpose| {
            Self::from_decomposition_entries(
                rows,
                columns,
                integer_entries(values, transpose),
                &self.domain_conditions,
                limits,
            )
        };
        Ok((
            make(self.rows, self.rows, smith.left, false)?,
            make(self.rows, self.columns, smith.values, false)?,
            make(self.columns, self.columns, smith.right_transposed, true)?,
        ))
    }

    fn dense_field(
        &self,
        work: &mut FieldWork,
        limits: SymbolicMatrixLimits,
    ) -> Result<Vec<Vec<RationalFunction>>, SymbolicMatrixError> {
        self.ensure_limits(limits)?;
        check_dense_cells(self.rows, self.columns, limits)?;
        let mut dense = vec![vec![RationalFunction::zero(); self.columns]; self.rows];
        for (row, column, expr) in self.iter_stored() {
            dense[row][column] = work.parse(expr)?;
        }
        Ok(dense)
    }

    fn from_dense_field(
        columns: usize,
        entries: Vec<Vec<RationalFunction>>,
        conditions: &BTreeSet<DomainCondition>,
        limits: SymbolicMatrixLimits,
    ) -> Result<Self, SymbolicMatrixError> {
        let rows = entries.len();
        let entries = entries.into_iter().enumerate().flat_map(|(row, entries)| {
            entries
                .into_iter()
                .enumerate()
                .filter_map(move |(column, value)| {
                    (!value.is_zero()).then_some((row, column, value))
                })
        });
        Self::from_field_entries(rows, columns, entries, conditions, limits)
    }

    pub(super) fn from_decomposition_entries<'a>(
        rows: usize,
        columns: usize,
        entries: impl IntoIterator<Item = (usize, usize, Expr)>,
        source_conditions: impl IntoIterator<Item = &'a DomainCondition>,
        limits: SymbolicMatrixLimits,
    ) -> Result<Self, SymbolicMatrixError> {
        let mut result = Self::from_triplets_with_limits(rows, columns, entries, limits)?;
        let mut conditions: BTreeSet<_> = result.domain_conditions.into_vec().into_iter().collect();
        for condition in source_conditions {
            extend_conditions(&mut conditions, std::slice::from_ref(condition), limits)?;
        }
        result.domain_conditions = conditions.into_iter().collect();
        Ok(result)
    }

    fn require_positive_pivot(
        &self,
        index: usize,
        pivot: &Expr,
    ) -> Result<(), SymbolicMatrixError> {
        let assumption = Predicate::positive(pivot.clone());
        match Assumptions::new().decide(&assumption) {
            PredicateDecision::True => Ok(()),
            PredicateDecision::False => Err(SymbolicMatrixError::NotPositiveDefinite),
            PredicateDecision::Unknown => {
                let condition =
                    DomainCondition::predicate(REAL_POSITIVE_DOMAIN_PREDICATE, [pivot.clone()]);
                if implies_condition(&self.domain_conditions, &condition)
                    == DomainImplication::Implied
                {
                    Ok(())
                } else {
                    Err(SymbolicMatrixError::CholeskyPositivityUndetermined { index })
                }
            }
        }
    }
}

fn check_dense_cells(
    rows: usize,
    columns: usize,
    limits: SymbolicMatrixLimits,
) -> Result<(), SymbolicMatrixError> {
    if rows.saturating_mul(columns) > limits.max_input_entries {
        return Err(resource_limit(
            SymbolicMatrixResource::InputEntries,
            limits.max_input_entries,
        ));
    }
    Ok(())
}

fn dense_identity<T: Clone>(size: usize, zero: T, one: T) -> Vec<Vec<T>> {
    let mut identity = vec![vec![zero; size]; size];
    for (index, row) in identity.iter_mut().enumerate() {
        row[index] = one.clone();
    }
    identity
}

struct OrthogonalColumn {
    vector: Vec<RationalFunction>,
    inverse_squared_norm: RationalFunction,
    inverse_norm: Expr,
}

fn field_dot(
    left: &[RationalFunction],
    right: &[RationalFunction],
    work: &mut FieldWork,
) -> Result<RationalFunction, SymbolicMatrixError> {
    let mut sum = RationalFunction::zero();
    for (left, right) in left
        .iter()
        .zip(right)
        .filter(|(l, r)| !l.is_zero() && !r.is_zero())
    {
        let product = work.mul(left, right)?;
        sum = work.add(&sum, &product)?;
    }
    Ok(sum)
}

fn half_power(base: Expr, numerator: i32) -> Expr {
    Expr::pow_rational(base, BigRational::new(numerator.into(), 2.into()))
        .expect("a positive squared norm or Cholesky pivot has a real half power")
}

struct SmithReduction {
    columns: usize,
    values: Vec<Vec<BigInt>>,
    left: Vec<Vec<BigInt>>,
    right_transposed: Vec<Vec<BigInt>>,
    remaining: usize,
}

impl SmithReduction {
    fn reduce_pivot(
        &mut self,
        pivot: usize,
        limits: SymbolicMatrixLimits,
    ) -> Result<bool, SymbolicMatrixError> {
        let Some((row, column)) = self.trailing_entry(pivot, |value| !value.is_zero()) else {
            return Ok(false);
        };
        self.swap_rows(pivot, row);
        self.swap_columns(pivot, column);
        // Euclidean remainders strictly decrease the pivot magnitude; a nondivisible
        // trailing entry is fed back into the pivot row before advancing.
        'reduce: loop {
            for row in pivot + 1..self.values.len() {
                if !self.values[row][pivot].is_zero() {
                    let quotient = &self.values[row][pivot] / &self.values[pivot][pivot];
                    self.add_row(row, pivot, -quotient, limits)?;
                    if !self.values[row][pivot].is_zero() {
                        self.swap_rows(pivot, row);
                        continue 'reduce;
                    }
                }
            }
            for column in pivot + 1..self.columns {
                if !self.values[pivot][column].is_zero() {
                    let quotient = &self.values[pivot][column] / &self.values[pivot][pivot];
                    self.add_column(column, pivot, -quotient, limits)?;
                    if !self.values[pivot][column].is_zero() {
                        self.swap_columns(pivot, column);
                        continue 'reduce;
                    }
                }
            }
            let diagonal = &self.values[pivot][pivot];
            if let Some((row, _)) =
                self.trailing_entry(pivot + 1, |value| !(value % diagonal).is_zero())
            {
                self.add_row(pivot, row, BigInt::one(), limits)?;
            } else {
                break;
            }
        }
        if self.values[pivot][pivot].is_negative() {
            self.charge(self.columns + self.values.len(), limits)?;
            for value in self.values[pivot].iter_mut().chain(&mut self.left[pivot]) {
                *value = -std::mem::take(value);
            }
        }
        Ok(true)
    }

    fn trailing_entry(
        &self,
        start: usize,
        predicate: impl Fn(&BigInt) -> bool,
    ) -> Option<(usize, usize)> {
        for (row, values) in self.values.iter().enumerate().skip(start) {
            if let Some(column) = values[start..].iter().position(&predicate) {
                return Some((row, start + column));
            }
        }
        None
    }

    fn swap_rows(&mut self, left: usize, right: usize) {
        self.values.swap(left, right);
        self.left.swap(left, right);
    }

    fn swap_columns(&mut self, left: usize, right: usize) {
        for row in &mut self.values {
            row.swap(left, right);
        }
        self.right_transposed.swap(left, right);
    }

    fn add_row(
        &mut self,
        target: usize,
        source: usize,
        scale: BigInt,
        limits: SymbolicMatrixLimits,
    ) -> Result<(), SymbolicMatrixError> {
        self.charge(self.columns + self.values.len(), limits)?;
        add_integer_row(&mut self.values, target, source, &scale);
        add_integer_row(&mut self.left, target, source, &scale);
        Ok(())
    }

    fn add_column(
        &mut self,
        target: usize,
        source: usize,
        scale: BigInt,
        limits: SymbolicMatrixLimits,
    ) -> Result<(), SymbolicMatrixError> {
        self.charge(self.columns + self.values.len(), limits)?;
        for row in &mut self.values {
            let update = &row[source] * &scale;
            row[target] += update;
        }
        add_integer_row(&mut self.right_transposed, target, source, &scale);
        Ok(())
    }

    fn charge(
        &mut self,
        count: usize,
        limits: SymbolicMatrixLimits,
    ) -> Result<(), SymbolicMatrixError> {
        self.remaining = self.remaining.checked_sub(count).ok_or_else(|| {
            resource_limit(
                SymbolicMatrixResource::ScalarOperations,
                limits.max_scalar_operations,
            )
        })?;
        Ok(())
    }
}

fn add_integer_row(matrix: &mut [Vec<BigInt>], target: usize, source: usize, scale: &BigInt) {
    let (target, source) = if target > source {
        let (leading, trailing) = matrix.split_at_mut(target);
        (&mut trailing[0], &leading[source])
    } else {
        let (leading, trailing) = matrix.split_at_mut(source);
        (&mut leading[target], &trailing[0])
    };
    for (value, update) in target.iter_mut().zip(source) {
        *value += update * scale;
    }
}

fn integer_entries(
    values: Vec<Vec<BigInt>>,
    transpose: bool,
) -> impl Iterator<Item = (usize, usize, Expr)> {
    values
        .into_iter()
        .enumerate()
        .flat_map(move |(row, values)| {
            values
                .into_iter()
                .enumerate()
                .filter_map(move |(column, value)| {
                    (!value.is_zero()).then(|| {
                        let (i, j) = if transpose {
                            (column, row)
                        } else {
                            (row, column)
                        };
                        (i, j, Expr::integer(value))
                    })
                })
        })
}
