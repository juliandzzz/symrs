use std::collections::BTreeMap;

use super::field::FieldWork;
use super::{
    SymbolicExprMatrix, SymbolicMatrixError, SymbolicMatrixLimits, SymbolicMatrixResource,
    resource_limit,
};
use crate::{DomainCondition, Expr, Polynomial, RationalFunction};

impl SymbolicExprMatrix {
    /// Inverts a square matrix of rational functions with exact algebraic coefficients.
    pub fn inverse(&self) -> Result<Self, SymbolicMatrixError> {
        self.inverse_with_limits(SymbolicMatrixLimits::default())
    }

    /// Inverts a square matrix under caller-selected elimination limits.
    pub fn inverse_with_limits(
        &self,
        limits: SymbolicMatrixLimits,
    ) -> Result<Self, SymbolicMatrixError> {
        self.ensure_square()?;
        if let Some(matrix) = self.dense_reduction_input(self.columns, limits)?
            && let Some(inverse) = symrs_algebra::linear::dense_modular::inverse_rational(&matrix)?
        {
            return Self::from_dense_solution(&inverse, self.domain_conditions.clone(), limits);
        }
        let result = if (1..=4).contains(&self.rows) {
            self.inverse_small(limits)
        } else {
            self.solve_with_limits(&Self::identity_with_limits(self.rows, limits)?, limits)
        };
        match result {
            Err(SymbolicMatrixError::Inconsistent | SymbolicMatrixError::Underdetermined) => {
                Err(SymbolicMatrixError::Singular)
            }
            result => result,
        }
    }

    fn inverse_small(&self, limits: SymbolicMatrixLimits) -> Result<Self, SymbolicMatrixError> {
        self.ensure_limits(limits)?;
        let mut work = self.field_work(None, None, limits)?;
        let cleared = ClearedRows::read(&self.entries, &mut work)?;
        let (entries, guard) = cleared.invert(&mut work, limits)?;
        let conditions = self.domain_conditions.iter().chain(guard.iter());
        Self::from_field_entries(
            self.rows,
            self.columns,
            entries.into_iter(),
            conditions,
            work.expressions(),
            limits,
        )
    }
}

type InverseEntries = Vec<(usize, usize, RationalFunction)>;

struct ClearedRows {
    entries: Vec<Vec<Polynomial>>,
    scales: Vec<Polynomial>,
    negative_one: Polynomial,
    minors: Vec<((u8, u8), Polynomial)>,
}

impl ClearedRows {
    fn read(
        rows: &[BTreeMap<usize, Expr>],
        work: &mut FieldWork,
    ) -> Result<Self, SymbolicMatrixError> {
        let mut entries = Vec::with_capacity(rows.len());
        let mut scales = Vec::with_capacity(rows.len());
        for source in rows {
            crate::check_cancelled()?;
            let values = work.read_row(source, 0)?;
            let mut denominators = Vec::new();
            for value in values.values() {
                let denominator = value.denominator();
                if !denominator.variables().is_empty() && !denominators.contains(&denominator) {
                    denominators.push(denominator);
                }
            }
            let scale = denominators
                .iter()
                .try_fold(Polynomial::one(), |product, factor| {
                    work.polynomial_mul(&product, factor)
                })?;
            let mut row = vec![Polynomial::zero(); rows.len()];
            for (&column, value) in &values {
                row[column] = denominators
                    .iter()
                    .filter(|&&factor| factor != value.denominator())
                    .try_fold(value.numerator().clone(), |numerator, factor| {
                        work.polynomial_mul(&numerator, factor)
                    })?;
            }
            entries.push(row);
            scales.push(scale);
        }
        Ok(Self {
            entries,
            scales,
            negative_one: Polynomial::from_expr(&Expr::integer(-1))?,
            minors: Vec::new(),
        })
    }

    fn invert(
        mut self,
        work: &mut FieldWork,
        limits: SymbolicMatrixLimits,
    ) -> Result<(InverseEntries, Option<DomainCondition>), SymbolicMatrixError> {
        let order = self.entries.len();
        let mask = (1 << order) - 1;
        let determinant = self.minor(mask, mask, work)?;
        if determinant.is_zero() {
            return Err(SymbolicMatrixError::Singular);
        }
        let denominator = self
            .scales
            .iter()
            .try_fold(Polynomial::one(), |product, scale| {
                work.polynomial_mul(&product, scale)
            })?;
        let reciprocal_det = work.quotient(denominator.clone(), determinant.clone())?;
        let guard = work.nonzero_condition(reciprocal_det.denominator())?;
        if order == 1 {
            return Ok((vec![(0, 0, reciprocal_det)], guard));
        }

        // B = D A is polynomial, so A⁻¹ = adj(B) D / det(B).
        let mut entries = Vec::new();
        let mut quotients = vec![(denominator, reciprocal_det)];
        for row in 0..order {
            crate::check_cancelled()?;
            for column in 0..order {
                let minor = self.minor(mask ^ (1 << column), mask ^ (1 << row), work)?;
                if minor.is_zero() {
                    continue;
                }
                if entries.len() == limits.max_nonzero_entries {
                    return Err(resource_limit(
                        SymbolicMatrixResource::MatrixEntries,
                        limits.max_nonzero_entries,
                    ));
                }
                let numerator = work.polynomial_mul(&minor, &self.scales[column])?;
                let mut value = if let Some((_, value)) = quotients
                    .iter()
                    .find(|(previous, _)| *previous == numerator)
                {
                    value.clone()
                } else {
                    let value = work.quotient(numerator.clone(), determinant.clone())?;
                    quotients.push((numerator, value.clone()));
                    value
                };
                if (row + column) % 2 != 0 {
                    value = value.neg();
                }
                entries.push((row, column, value));
            }
        }
        Ok((entries, guard))
    }

    fn minor(
        &mut self,
        rows: u8,
        columns: u8,
        work: &mut FieldWork,
    ) -> Result<Polynomial, SymbolicMatrixError> {
        let row = rows.trailing_zeros() as usize;
        let remaining_rows = rows & (rows - 1);
        if remaining_rows == 0 {
            return Ok(self.entries[row][columns.trailing_zeros() as usize].clone());
        }
        let key = (rows, columns);
        if let Some((_, value)) = self.minors.iter().find(|(cached, _)| *cached == key) {
            return Ok(value.clone());
        }
        let mut sum = Polynomial::zero();
        for (position, column) in (0..self.entries.len())
            .filter(|&column| columns & (1 << column) != 0)
            .enumerate()
        {
            if self.entries[row][column].is_zero() {
                continue;
            }
            let minor = self.minor(remaining_rows, columns ^ (1 << column), work)?;
            if minor.is_zero() {
                continue;
            }
            let mut term = work.polynomial_mul(&self.entries[row][column], &minor)?;
            if position % 2 != 0 {
                term = work.polynomial_mul(&term, &self.negative_one)?;
            }
            sum = if sum.is_zero() {
                term
            } else {
                work.polynomial_add(&sum, &term)?
            };
        }
        self.minors.push((key, sum.clone()));
        Ok(sum)
    }
}
