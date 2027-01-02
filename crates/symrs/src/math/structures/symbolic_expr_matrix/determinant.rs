use rayon::prelude::*;

use super::berkowitz;
use super::elimination::Reduction;
use super::field::{FieldRow, FieldWork};
use super::{
    SymbolicExprMatrix, SymbolicMatrixError, SymbolicMatrixLimits, SymbolicMatrixResource,
    check_expression, conditions_contain_symbol, resource_limit,
};
use crate::{Expr, RationalFunction, Symbol};

impl SymbolicExprMatrix {
    /// Computes the exact determinant of a square matrix over rational functions with algebraic coefficients.
    pub fn determinant(&self) -> Result<Expr, SymbolicMatrixError> {
        self.determinant_with_limits(SymbolicMatrixLimits::default())
    }

    /// Computes a determinant under caller-selected bounds, retaining source guards.
    pub fn determinant_with_limits(
        &self,
        limits: SymbolicMatrixLimits,
    ) -> Result<Expr, SymbolicMatrixError> {
        self.ensure_limits(limits)?;
        self.ensure_square()?;
        check_determinant_dimension(self.rows, limits)?;
        let mut work = self.field_work(None, None, limits)?;
        if let Some(matrix) = self.dense_input(&mut work, None, limits)?
            && let Some(determinant) =
                symrs_algebra::linear::dense_modular::determinant_rational(&matrix)?
        {
            work.charge(self.rows)?;
            let value = RationalFunction::from_rational(determinant);
            return self.determinant_expression(&value, &work, limits);
        }
        let entries = self.read_field_rows(&mut work)?;
        let value = Reduction::determinant(entries, &mut work, limits)?;
        self.determinant_expression(&value, &work, limits)
    }

    pub(super) fn determinant_expression(
        &self,
        value: &RationalFunction,
        work: &FieldWork,
        limits: SymbolicMatrixLimits,
    ) -> Result<Expr, SymbolicMatrixError> {
        work.check_terms(value)?;
        self.guarded_determinant(work.expressions().convert(value)?, limits)
    }

    pub(super) fn guarded_determinant(
        &self,
        result: Expr,
        limits: SymbolicMatrixLimits,
    ) -> Result<Expr, SymbolicMatrixError> {
        let result = result.with_conditions(self.domain_conditions.iter().cloned());
        check_expression(&result, limits)?;
        if result.domain_conditions().len() > limits.max_domain_conditions {
            return Err(resource_limit(
                SymbolicMatrixResource::DomainConditions,
                limits.max_domain_conditions,
            ));
        }
        Ok(result)
    }

    /// Computes the transpose of the cofactor matrix over rational functions with algebraic coefficients.
    pub fn adjugate(&self) -> Result<Self, SymbolicMatrixError> {
        self.adjugate_with_limits(SymbolicMatrixLimits::default())
    }

    /// Computes the adjugate subject to caller-selected cofactor bounds.
    pub fn adjugate_with_limits(
        &self,
        limits: SymbolicMatrixLimits,
    ) -> Result<Self, SymbolicMatrixError> {
        self.ensure_square()?;
        self.ensure_limits(limits)?;
        let order = self.rows;
        check_determinant_dimension(order, limits)?;
        if order <= 1 {
            let entries = (order == 1).then(|| (0, 0, RationalFunction::one()));
            return Self::from_field_entries(
                order,
                order,
                entries.into_iter(),
                self.domain_conditions.iter(),
                super::field::FieldExprs::default(),
                limits,
            );
        }
        let cells = order
            .checked_mul(order)
            .ok_or(SymbolicMatrixError::DimensionOverflow {
                rows: order,
                columns: order,
            })?;
        let mut work = self.field_work(None, None, limits)?;
        let entries = self.read_field_rows(&mut work)?;
        let cofactor = |index: usize, work: &mut FieldWork| -> Result<_, SymbolicMatrixError> {
            crate::check_cancelled()?;
            let (row, column) = (index / order, index % order);
            let minor = entries
                .iter()
                .enumerate()
                .filter(|(index, _)| *index != column)
                .map(|(_, entries)| {
                    entries
                        .iter()
                        .filter(|(index, _)| **index != row)
                        .map(|(&index, value)| (index - usize::from(index > row), value.clone()))
                        .collect()
                })
                .collect();
            let value = Reduction::determinant(minor, work, limits)?;
            Ok((
                row,
                column,
                if (row + column) % 2 == 0 {
                    value
                } else {
                    value.neg()
                },
            ))
        };
        let total_work = (order - 1)
            .checked_pow(3)
            .and_then(|cost| cost.checked_mul(2))
            .and_then(|cost| cost.checked_mul(cells));
        let values = if total_work.is_some_and(|cost| (4_096..=work.remaining()).contains(&cost))
            && cells <= limits.max_nonzero_entries
        {
            super::check_storage::<((usize, usize, RationalFunction), usize)>(order, order)?;
            let active = crate::ActiveCancellation::snapshot();
            let jobs = (0..cells)
                .into_par_iter()
                .map(|index| {
                    active.enter(|| {
                        let mut local = work.fork();
                        let value = cofactor(index, &mut local)?;
                        Ok((value, local.operations()))
                    })
                })
                .collect::<Result<Vec<_>, SymbolicMatrixError>>()?;
            jobs.into_iter()
                .map(|(value, operations)| {
                    work.charge(operations)?;
                    Ok(value)
                })
                .collect::<Result<Vec<_>, SymbolicMatrixError>>()?
        } else {
            let mut values = Vec::new();
            for index in 0..cells {
                let (r, c, value) = cofactor(index, &mut work)?;
                if !value.is_zero() {
                    if values.len() == limits.max_nonzero_entries {
                        return Err(resource_limit(
                            SymbolicMatrixResource::MatrixEntries,
                            limits.max_nonzero_entries,
                        ));
                    }
                    values.push((r, c, value));
                }
            }
            values
        };
        Self::from_field_entries(
            order,
            order,
            values.into_iter(),
            self.domain_conditions.iter(),
            work.expressions(),
            limits,
        )
    }

    /// Computes `det(lambda I - A)` over rational functions with algebraic coefficients.
    ///
    /// The indeterminate must be distinct from every matrix variable and guard
    /// variable. The result retains the domain restrictions of the source entries.
    pub fn characteristic_polynomial(
        &self,
        variable: &Symbol,
    ) -> Result<Expr, SymbolicMatrixError> {
        self.characteristic_polynomial_with_limits(variable, SymbolicMatrixLimits::default())
    }

    /// Computes a characteristic polynomial under caller-selected limits.
    pub fn characteristic_polynomial_with_limits(
        &self,
        variable: &Symbol,
        limits: SymbolicMatrixLimits,
    ) -> Result<Expr, SymbolicMatrixError> {
        self.check_spectral_input(variable, limits)?;
        let mut work = self.field_work(None, Some(variable), limits)?;
        let value = self.characteristic_rational_function(variable, &mut work, limits)?;
        self.determinant_expression(&value, &work, limits)
    }

    pub(super) fn characteristic_rational_function(
        &self,
        variable: &Symbol,
        work: &mut FieldWork,
        limits: SymbolicMatrixLimits,
    ) -> Result<RationalFunction, SymbolicMatrixError> {
        if let Some(entries) = self.rational_entries()? {
            let coefficients = berkowitz::rational_characteristic(self.rows, &entries, work)?;
            let value = RationalFunction::from_polynomial(coefficients.to_polynomial(variable));
            work.check_terms(&value)?;
            return Ok(value);
        }
        let rows = self.read_field_rows(work)?;
        if self.rows >= 4
            && self.stored_entries >= self.rows.saturating_mul(2)
            && work.remaining() >= self.rows.saturating_mul(2)
        {
            let lambda = RationalFunction::variable(variable.clone());
            let mut shifted = rows.clone();
            for (i, row) in shifted.iter_mut().enumerate() {
                for value in row.values_mut() {
                    *value = value.neg();
                }
                let diagonal = match row.get(&i) {
                    Some(value) => work.add(value, &lambda)?,
                    None => lambda.clone(),
                };
                row.insert(i, diagonal);
            }
            if let Some(value) = super::modular_determinant::determinant(&shifted, work, limits)? {
                return Ok(value);
            }
        }
        berkowitz::characteristic(&rows, variable, work)
    }

    pub(super) fn check_spectral_input(
        &self,
        variable: &Symbol,
        limits: SymbolicMatrixLimits,
    ) -> Result<(), SymbolicMatrixError> {
        self.ensure_square()?;
        self.ensure_limits(limits)?;
        check_determinant_dimension(self.rows, limits)?;
        if conditions_contain_symbol(&self.domain_conditions, variable)
            || self
                .iter_stored()
                .any(|(_, _, entry)| entry.contains_symbol(variable))
        {
            return Err(SymbolicMatrixError::CharacteristicVariableConflict(
                variable.name().to_owned(),
            ));
        }
        Ok(())
    }

    fn read_field_rows(&self, work: &mut FieldWork) -> Result<Vec<FieldRow>, SymbolicMatrixError> {
        self.entries
            .iter()
            .map(|row| work.read_row(row, 0))
            .collect()
    }
}

pub(super) fn check_determinant_dimension(
    dimension: usize,
    limits: SymbolicMatrixLimits,
) -> Result<(), SymbolicMatrixError> {
    if dimension > limits.max_determinant_dimension {
        return Err(resource_limit(
            SymbolicMatrixResource::DeterminantDimension,
            limits.max_determinant_dimension,
        ));
    }
    Ok(())
}

#[cfg(test)]
mod determinant_tests {
    use super::*;
    use crate::DomainCondition;

    #[test]
    fn rational_determinant_retains_source_domain() {
        let t = Expr::symbol("t");
        let t2 = Expr::pow(t.clone(), 2).unwrap();
        let reciprocal = Expr::pow(t.clone(), -1).unwrap();
        let singular = SymbolicExprMatrix::from_rows(vec![
            vec![reciprocal.clone(), Expr::integer(1)],
            vec![Expr::integer(1), Expr::mul([t2, reciprocal.clone()])],
        ])
        .unwrap();
        assert_eq!(
            singular.determinant().unwrap(),
            Expr::integer(0).with_domain_condition(DomainCondition::NonZero(t))
        );

        let diagonal = SymbolicExprMatrix::from_rows(vec![
            vec![reciprocal.clone(), Expr::integer(0)],
            vec![Expr::integer(0), Expr::integer(2)],
        ])
        .unwrap();
        assert_eq!(
            diagonal.determinant().unwrap(),
            Expr::mul([Expr::integer(2), reciprocal])
        );
    }
}
