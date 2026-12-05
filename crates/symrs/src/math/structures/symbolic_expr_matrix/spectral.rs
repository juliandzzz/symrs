use std::collections::BTreeMap;

use rayon::prelude::*;

use super::field::{FieldRow, FieldWork};
use super::polynomial::{check_determinant_dimension, conditions_contain_symbol};
use super::{
    SymbolicExprMatrix, SymbolicMatrixError, SymbolicMatrixLimits, SymbolicMatrixResource,
    check_expression, resource_limit,
};
use crate::math::reasoning::radical_roots::radical_roots;
use crate::multivariate_factorization::{
    MultivariateFactorizationLimits, MultivariateFactorizationOutcome,
    factor_multivariate_polynomial_with_limits,
};
use crate::{Expr, Polynomial, RationalFunction, RationalFunctionError, Symbol};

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
        let rows: Vec<_> = entries.iter().collect();
        let columns: Vec<_> = (0..self.columns).collect();
        let value = determinant(&rows, &columns, &mut work)?;
        work.check_terms(&value)?;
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
            let minor_rows = entries
                .iter()
                .enumerate()
                .filter_map(|(i, row)| (i != column).then_some(row))
                .collect::<Vec<_>>();
            let minor_columns = (0..order).filter(|&i| i != row).collect::<Vec<_>>();
            let value = determinant(&minor_rows, &minor_columns, work)?;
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
        let cofactor_work = (2..order).fold(0usize, |work, size| {
            size.saturating_mul(work.saturating_add(2))
        });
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

    /// Returns exact eigenvalues and algebraic multiplicities where the characteristic
    /// polynomial splits into factors with supported radical formulas.
    pub fn eigenvalues(
        &self,
        variable: &Symbol,
    ) -> Result<Vec<(Expr, usize)>, SymbolicMatrixError> {
        self.eigenvalues_with_limits(variable, SymbolicMatrixLimits::default())
    }

    /// Computes exact eigenvalues under caller-selected determinant and expression bounds.
    pub fn eigenvalues_with_limits(
        &self,
        variable: &Symbol,
        limits: SymbolicMatrixLimits,
    ) -> Result<Vec<(Expr, usize)>, SymbolicMatrixError> {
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
        let mut roots = BTreeMap::<Expr, usize>::new();
        if !self.iter_stored().any(|(row, col, _)| row < col)
            || !self.iter_stored().any(|(row, col, _)| row > col)
        {
            let mut work = FieldWork::new(limits);
            for i in 0..self.rows {
                let entry = self.entry(i, i)?;
                let entry = match work.parse(&entry) {
                    Ok(value) => value.to_expr()?,
                    Err(SymbolicMatrixError::RationalFunction(
                        RationalFunctionError::UnsupportedExpression(_),
                    )) => entry,
                    Err(error) => return Err(error),
                };
                *roots
                    .entry(entry.with_conditions(self.domain_conditions.iter().cloned()))
                    .or_default() += 1;
            }
        } else {
            let mut work = FieldWork::new(limits);
            let mut matrix = self.read_field_rows(&mut work)?;
            let lambda = RationalFunction::variable(variable.clone());
            for (row, entries) in matrix.iter_mut().enumerate() {
                for entry in entries.values_mut() {
                    *entry = entry.neg();
                }
                let value = if let Some(value) = entries.get(&row) {
                    work.add(&lambda, value)?
                } else {
                    lambda.clone()
                };
                entries.insert(row, value);
            }
            let rows = matrix.iter().collect::<Vec<_>>();
            let columns = (0..self.columns).collect::<Vec<_>>();
            let characteristic = determinant(&rows, &columns, &mut work)?;
            let polynomial = characteristic.numerator();
            let factor_limits = MultivariateFactorizationLimits::default();
            let factor_limits = MultivariateFactorizationLimits {
                max_input_terms: factor_limits
                    .max_input_terms
                    .min(limits.max_polynomial_terms),
                max_recombination_subsets: factor_limits
                    .max_recombination_subsets
                    .min(work.remaining()),
                ..factor_limits
            };
            let mut insert_roots = |factor: &Polynomial, multiplicity| {
                let coefficients = coefficients(factor, variable);
                let degree = coefficients.len() - 1;
                if degree != 0 {
                    let values = radical_roots(&coefficients)
                        .ok_or(SymbolicMatrixError::EigenvaluesUnavailable { degree })?;
                    for (value, local) in values {
                        let value = value.with_conditions(self.domain_conditions.iter().cloned());
                        *roots.entry(value).or_default() += multiplicity * local;
                    }
                }
                Ok::<_, SymbolicMatrixError>(())
            };
            match factor_multivariate_polynomial_with_limits(polynomial, factor_limits)? {
                MultivariateFactorizationOutcome::Complete(factorization) => {
                    for factor in factorization.factors() {
                        insert_roots(factor.polynomial(), factor.multiplicity() as usize)?;
                    }
                }
                MultivariateFactorizationOutcome::ResourceExhausted(_) => {
                    insert_roots(polynomial, 1)?
                }
                MultivariateFactorizationOutcome::Zero => {
                    unreachable!("characteristic polynomial has a nonzero leading term")
                }
            }
        }
        for root in roots.keys() {
            check_expression(root, limits)?;
            if root.domain_conditions().len() > limits.max_domain_conditions {
                return Err(resource_limit(
                    SymbolicMatrixResource::DomainConditions,
                    limits.max_domain_conditions,
                ));
            }
        }
        Ok(roots.into_iter().collect())
    }

    fn read_field_rows(&self, work: &mut FieldWork) -> Result<Vec<FieldRow>, SymbolicMatrixError> {
        self.entries
            .iter()
            .map(|row| work.read_row(row, 0))
            .collect()
    }
}

fn determinant(
    rows: &[&FieldRow],
    columns: &[usize],
    work: &mut FieldWork,
) -> Result<RationalFunction, SymbolicMatrixError> {
    match rows {
        [] => Ok(RationalFunction::one()),
        [row] => Ok(row
            .get(&columns[0])
            .cloned()
            .unwrap_or_else(RationalFunction::zero)),
        [first, remaining @ ..] => {
            let mut sum = RationalFunction::zero();
            for (index, column) in columns.iter().enumerate() {
                let Some(entry) = first.get(column) else {
                    continue;
                };
                let minor_columns = columns
                    .iter()
                    .enumerate()
                    .filter_map(|(i, column)| (i != index).then_some(*column))
                    .collect::<Vec<_>>();
                let minor = determinant(remaining, &minor_columns, work)?;
                if minor.is_zero() {
                    continue;
                }
                let term = work.mul(entry, &minor)?;
                let signed = if index % 2 == 0 { term } else { term.neg() };
                sum = if sum.is_zero() {
                    signed
                } else {
                    work.add(&sum, &signed)?
                };
            }
            Ok(sum)
        }
    }
}

fn coefficients(polynomial: &Polynomial, variable: &Symbol) -> Vec<Expr> {
    let Some(slot) = polynomial
        .variables()
        .iter()
        .position(|symbol| symbol == variable)
    else {
        return vec![polynomial.to_expr()];
    };
    let mut groups = Vec::<Vec<Expr>>::new();
    for (powers, coefficient) in polynomial.terms() {
        let power = powers[slot] as usize;
        if groups.len() <= power {
            groups.resize_with(power + 1, Vec::new);
        }
        let scalar = Expr::from_rational(coefficient.clone())
            .expect("polynomial coefficients are normalized rationals");
        let factors = polynomial
            .variables()
            .iter()
            .zip(powers)
            .enumerate()
            .filter(|(index, (_, exponent))| *index != slot && **exponent > 0)
            .map(|(_, (symbol, &exponent))| {
                Expr::pow(Expr::symbol(symbol.name()), exponent)
                    .expect("nonnegative polynomial exponent")
            });
        groups[power].push(Expr::mul(std::iter::once(scalar).chain(factors)));
    }
    groups.into_iter().map(Expr::add).collect()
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
