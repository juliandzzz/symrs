use rayon::prelude::*;

use super::elimination::Reduction;
use super::field::{FieldRow, FieldWork};
use super::{
    SymbolicExprMatrix, SymbolicMatrixError, SymbolicMatrixLimits, SymbolicMatrixResource,
    check_expression, resource_limit,
};
use crate::{DomainCondition, Expr, RationalFunction, Symbol};

impl SymbolicExprMatrix {
    /// Computes the exact determinant of a square rational-function matrix.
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
        let mut work = FieldWork::new(limits);
        let entries = self.read_field_rows(&mut work)?;
        let value = Reduction::determinant(entries, &mut work, limits)?;
        self.determinant_expression(&value, &work, limits)
    }

    fn determinant_expression(
        &self,
        value: &RationalFunction,
        work: &FieldWork,
        limits: SymbolicMatrixLimits,
    ) -> Result<Expr, SymbolicMatrixError> {
        work.check_terms(value)?;
        let result = value
            .to_expr()?
            .with_conditions(self.domain_conditions.iter().cloned());
        check_expression(&result, limits)?;
        if result.domain_conditions().len() > limits.max_domain_conditions {
            return Err(resource_limit(
                SymbolicMatrixResource::DomainConditions,
                limits.max_domain_conditions,
            ));
        }
        Ok(result)
    }

    /// Computes the transpose of the cofactor matrix over the rational-function field.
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
                limits,
            );
        }
        let cells = order
            .checked_mul(order)
            .ok_or(SymbolicMatrixError::DimensionOverflow {
                rows: order,
                columns: order,
            })?;
        let mut work = FieldWork::new(limits);
        let entries = self.read_field_rows(&mut work)?;
        let cofactor = |index: usize, work: &mut FieldWork| {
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
        let cofactor_work = 2usize.saturating_mul((order - 1).saturating_pow(3));
        let total_work = cells.saturating_mul(cofactor_work);
        let values = if total_work >= 4_096
            && total_work <= work.remaining()
            && cells <= limits.max_nonzero_entries
        {
            let jobs = (0..cells)
                .into_par_iter()
                .map(|index| {
                    let mut local = FieldWork::new(limits);
                    let value = cofactor(index, &mut local)?;
                    Ok((value, local.operations()))
                })
                .collect::<Vec<Result<_, SymbolicMatrixError>>>();
            jobs.into_iter()
                .map(|job| {
                    let (value, operations) = job?;
                    work.charge(operations)?;
                    Ok(value)
                })
                .collect::<Result<Vec<_>, SymbolicMatrixError>>()?
        } else {
            (0..cells)
                .map(|index| cofactor(index, &mut work))
                .collect::<Result<Vec<_>, SymbolicMatrixError>>()?
        };
        Self::from_field_entries(
            order,
            order,
            values.into_iter(),
            self.domain_conditions.iter(),
            limits,
        )
    }

    /// Computes `det(lambda I - A)` over the exact rational-function field.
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
        let mut work = FieldWork::new(limits);
        let value = self.characteristic_rational_function(variable, &mut work, limits)?;
        self.determinant_expression(&value, &work, limits)
    }

    pub(super) fn characteristic_rational_function(
        &self,
        variable: &Symbol,
        work: &mut FieldWork,
        limits: SymbolicMatrixLimits,
    ) -> Result<RationalFunction, SymbolicMatrixError> {
        let mut rows = self.read_field_rows(work)?;
        let lambda = RationalFunction::variable(variable.clone());
        for (row, entries) in rows.iter_mut().enumerate() {
            for entry in entries.values_mut() {
                *entry = entry.neg();
            }
            let value = match entries.remove(&row) {
                Some(value) => work.add(&lambda, &value)?,
                None => lambda.clone(),
            };
            entries.insert(row, value);
        }
        Reduction::determinant(rows, work, limits)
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

pub(super) fn conditions_contain_symbol(conditions: &[DomainCondition], symbol: &Symbol) -> bool {
    conditions.iter().any(|condition| match condition {
        DomainCondition::NonZero(expression) => expression.contains_symbol(symbol),
        DomainCondition::Predicate { args, .. } => {
            args.iter().any(|argument| argument.contains_symbol(symbol))
        }
    })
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
