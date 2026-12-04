use num_traits::{Signed, ToPrimitive, Zero};

use super::{
    SymbolicExprMatrix, SymbolicMatrixError, SymbolicMatrixLimits, SymbolicMatrixResource,
    check_expression, resource_limit,
};
use crate::{DomainCondition, Expr, ExprView, Polynomial, Symbol};

impl SymbolicExprMatrix {
    /// Computes the exact symbolic determinant of a square polynomial matrix.
    ///
    /// The value is returned as Expr and carries matrix-level domain
    /// restrictions. Determinants are limited to a small order and use the
    /// existing Polynomial arithmetic; non-polynomial or guarded scalar entries
    /// are rejected.
    pub fn determinant(&self) -> Result<Expr, SymbolicMatrixError> {
        self.determinant_with_limits(SymbolicMatrixLimits::default())
    }

    /// Computes a polynomial determinant subject to caller-selected limits.
    pub fn determinant_with_limits(
        &self,
        limits: SymbolicMatrixLimits,
    ) -> Result<Expr, SymbolicMatrixError> {
        self.ensure_limits(limits)?;
        self.ensure_square()?;
        check_determinant_dimension(self.rows, limits)?;
        let mut work = PolynomialWork::new(limits)?;
        let entries = self.polynomial_entries(limits)?;
        let determinant = determinant_polynomial(&entries, &mut work)?;
        work.check_terms(&determinant)?;
        Ok(determinant
            .to_expr()
            .with_conditions(self.domain_conditions.iter().cloned()))
    }

    /// Computes det(lambda I - A) as an exact symbolic polynomial expression.
    ///
    /// The indeterminate must be distinct from every matrix variable and guard
    /// variable. Polynomial and determinant work obeys the configured limits.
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
        self.ensure_limits(limits)?;
        self.ensure_square()?;
        check_determinant_dimension(self.rows, limits)?;
        if conditions_contain_symbol(&self.domain_conditions, variable) {
            return Err(SymbolicMatrixError::CharacteristicVariableConflict(
                variable.name().to_owned(),
            ));
        }
        let mut work = PolynomialWork::new(limits)?;
        let matrix = self.polynomial_entries(limits)?;
        if matrix
            .iter()
            .flatten()
            .any(|entry| entry.variables().contains(variable))
        {
            return Err(SymbolicMatrixError::CharacteristicVariableConflict(
                variable.name().to_owned(),
            ));
        }
        let variable_expr = Expr::symbol(variable.name());
        let variable_polynomial = polynomial_from_expr(&variable_expr, limits)?;
        let mut characteristic_matrix = vec![vec![Polynomial::zero(); self.columns]; self.rows];
        for row in 0..self.rows {
            for column in 0..self.columns {
                let negative_entry = work.mul(&work.negative_one.clone(), &matrix[row][column])?;
                characteristic_matrix[row][column] = if row == column {
                    work.add(&variable_polynomial, &negative_entry)?
                } else {
                    negative_entry
                };
            }
        }
        let polynomial = determinant_polynomial(&characteristic_matrix, &mut work)?;
        work.check_terms(&polynomial)?;
        Ok(polynomial
            .to_expr()
            .with_conditions(self.domain_conditions.iter().cloned()))
    }

    fn polynomial_entries(
        &self,
        limits: SymbolicMatrixLimits,
    ) -> Result<Vec<Vec<Polynomial>>, SymbolicMatrixError> {
        let mut matrix = vec![vec![Polynomial::zero(); self.columns]; self.rows];
        for (row, column, expression) in self.iter_stored() {
            matrix[row][column] = polynomial_from_expr(expression, limits)?;
        }
        Ok(matrix)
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

struct PolynomialWork {
    limits: SymbolicMatrixLimits,
    operations: usize,
    negative_one: Polynomial,
}

impl PolynomialWork {
    fn new(limits: SymbolicMatrixLimits) -> Result<Self, SymbolicMatrixError> {
        let negative_one = Polynomial::from_expr(&Expr::integer(-1))?;
        Ok(Self {
            limits,
            operations: 0,
            negative_one,
        })
    }

    fn charge(&mut self) -> Result<(), SymbolicMatrixError> {
        if self.operations >= self.limits.max_polynomial_operations {
            return Err(resource_limit(
                SymbolicMatrixResource::PolynomialOperations,
                self.limits.max_polynomial_operations,
            ));
        }
        self.operations += 1;
        Ok(())
    }

    fn add(
        &mut self,
        left: &Polynomial,
        right: &Polynomial,
    ) -> Result<Polynomial, SymbolicMatrixError> {
        self.charge()?;
        let result = left + right;
        self.check_terms(&result)?;
        Ok(result)
    }

    fn mul(
        &mut self,
        left: &Polynomial,
        right: &Polynomial,
    ) -> Result<Polynomial, SymbolicMatrixError> {
        self.charge()?;
        let result = left.mul(right)?;
        self.check_terms(&result)?;
        Ok(result)
    }

    fn check_terms(&self, polynomial: &Polynomial) -> Result<(), SymbolicMatrixError> {
        if polynomial.term_count() > self.limits.max_polynomial_terms {
            return Err(resource_limit(
                SymbolicMatrixResource::PolynomialTerms,
                self.limits.max_polynomial_terms,
            ));
        }
        Ok(())
    }
}

pub(super) fn polynomial_from_expr(
    expression: &Expr,
    limits: SymbolicMatrixLimits,
) -> Result<Polynomial, SymbolicMatrixError> {
    check_expression(expression, limits)?;
    if let Some(estimated_terms) =
        estimate_polynomial_terms(expression, limits.max_polynomial_terms)?
        && estimated_terms > limits.max_polynomial_terms
    {
        return Err(resource_limit(
            SymbolicMatrixResource::PolynomialTerms,
            limits.max_polynomial_terms,
        ));
    }
    let polynomial = Polynomial::from_expr(expression)?;
    if polynomial.term_count() > limits.max_polynomial_terms {
        return Err(resource_limit(
            SymbolicMatrixResource::PolynomialTerms,
            limits.max_polynomial_terms,
        ));
    }
    Ok(polynomial)
}

fn estimate_polynomial_terms(
    expression: &Expr,
    limit: usize,
) -> Result<Option<usize>, SymbolicMatrixError> {
    match expression.view() {
        ExprView::Rational(value) => Ok(Some(usize::from(!value.is_zero()))),
        ExprView::Symbol(_) => Ok(Some(1)),
        ExprView::Add(terms) => {
            let mut count = 0usize;
            for term in terms {
                let Some(term_count) = estimate_polynomial_terms(term, limit)? else {
                    return Ok(None);
                };
                count = capped_add(count, term_count, limit)?;
            }
            Ok(Some(count))
        }
        ExprView::Mul(factors) => {
            let mut count = 1usize;
            for factor in factors {
                let Some(factor_count) = estimate_polynomial_terms(factor, limit)? else {
                    return Ok(None);
                };
                count = capped_multiply(count, factor_count, limit)?;
            }
            Ok(Some(count))
        }
        ExprView::Pow { base, exponent } => {
            if exponent.is_negative() {
                return Ok(None);
            }
            let Some(exponent) = exponent.to_usize() else {
                return Err(resource_limit(
                    SymbolicMatrixResource::PolynomialTerms,
                    limit,
                ));
            };
            let Some(base_count) = estimate_polynomial_terms(base, limit)? else {
                return Ok(None);
            };
            Ok(Some(capped_power(base_count, exponent, limit)?))
        }
        ExprView::Function { .. } => Ok(None),
        ExprView::RationalPow { .. } => Ok(None),
    }
}

fn capped_add(left: usize, right: usize, limit: usize) -> Result<usize, SymbolicMatrixError> {
    let Some(total) = left.checked_add(right) else {
        return Err(resource_limit(
            SymbolicMatrixResource::PolynomialTerms,
            limit,
        ));
    };
    if total > limit {
        return Err(resource_limit(
            SymbolicMatrixResource::PolynomialTerms,
            limit,
        ));
    }
    Ok(total)
}

fn capped_multiply(left: usize, right: usize, limit: usize) -> Result<usize, SymbolicMatrixError> {
    let Some(product) = left.checked_mul(right) else {
        return Err(resource_limit(
            SymbolicMatrixResource::PolynomialTerms,
            limit,
        ));
    };
    if product > limit {
        return Err(resource_limit(
            SymbolicMatrixResource::PolynomialTerms,
            limit,
        ));
    }
    Ok(product)
}

fn capped_power(base: usize, exponent: usize, limit: usize) -> Result<usize, SymbolicMatrixError> {
    let mut exponent = exponent;
    let mut base = base;
    let mut result = 1usize;
    while exponent > 0 {
        if exponent & 1 == 1 {
            result = capped_multiply(result, base, limit)?;
        }
        exponent >>= 1;
        if exponent > 0 {
            base = capped_multiply(base, base, limit)?;
        }
    }
    Ok(result)
}

fn determinant_polynomial(
    matrix: &[Vec<Polynomial>],
    work: &mut PolynomialWork,
) -> Result<Polynomial, SymbolicMatrixError> {
    match matrix.len() {
        0 => return Ok(Polynomial::one()),
        1 => return Ok(matrix[0][0].clone()),
        _ => {}
    }
    let mut determinant = Polynomial::zero();
    for column in 0..matrix.len() {
        if matrix[0][column].is_zero() {
            continue;
        }
        let minor = matrix
            .iter()
            .skip(1)
            .map(|row| {
                row.iter()
                    .enumerate()
                    .filter(|(minor_column, _)| *minor_column != column)
                    .map(|(_, entry)| entry.clone())
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let subdeterminant = determinant_polynomial(&minor, work)?;
        let mut term = work.mul(&matrix[0][column], &subdeterminant)?;
        if column % 2 == 1 {
            term = work.mul(&work.negative_one.clone(), &term)?;
        }
        determinant = work.add(&determinant, &term)?;
    }
    Ok(determinant)
}

pub(super) fn conditions_contain_symbol(conditions: &[DomainCondition], symbol: &Symbol) -> bool {
    conditions.iter().any(|condition| match condition {
        DomainCondition::NonZero(expression) => expression.contains_symbol(symbol),
        DomainCondition::Predicate { args, .. } => {
            args.iter().any(|argument| argument.contains_symbol(symbol))
        }
    })
}
