use std::collections::{BTreeMap, BTreeSet};

use symrs_algebra::UniPolynomial;
use symrs_algebra::extension::{ExtPoly, factor_over_extension_with_limits};
use symrs_algebra::parametric::sparse::split_variable;

use super::determinant::check_determinant_dimension;
use super::field::{FieldWork, RationalEntry};
use super::number_field::{conjugates, embed, rational_eigenspaces};
use super::{
    SymbolicExprMatrix, SymbolicMatrixError, SymbolicMatrixLimits, SymbolicMatrixResource,
    check_expression, extend_conditions, resource_limit,
};
use crate::math::RationalFunctionError;
use crate::math::multivariate_factorization::{
    MultivariateFactorizationLimits, MultivariateFactorizationOutcome,
    factor_multivariate_polynomial_with_limits,
};
use crate::math::reasoning::radical_roots::radical_roots;
use crate::{DomainCondition, Expr, Polynomial, Symbol};

type Eigenspace<M> = (Expr, usize, Vec<M>);

impl SymbolicExprMatrix {
    /// Returns exact eigenvalues and algebraic multiplicities where the characteristic
    /// polynomial factors have supported radicals or certified indexed roots.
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
        self.check_spectral_input(variable, limits)?;
        let mut work = self.field_work(None, Some(variable), limits)?;
        let mut roots = BTreeMap::<Expr, usize>::new();
        if !self.iter_stored().any(|(row, col, _)| row < col)
            || !self.iter_stored().any(|(row, col, _)| row > col)
        {
            for i in 0..self.rows {
                let entry = self.entry(i, i)?;
                let entry = match work.parse(&entry) {
                    Ok(value) => work.expressions().convert(&value)?,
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
            let characteristic =
                self.characteristic_rational_function(variable, &mut work, limits)?;
            let polynomial = characteristic.numerator();
            let values = if let Some(input) = work.algebraic_polynomial(polynomial, variable)? {
                algebraic_roots(&input, &work)?
            } else {
                self.symbolic_roots(polynomial, variable, &work, limits)?
            };
            for (value, multiplicity) in values {
                let value = value.with_conditions(self.domain_conditions.iter().cloned());
                *roots.entry(value).or_default() += multiplicity;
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

    fn symbolic_roots(
        &self,
        polynomial: &Polynomial,
        variable: &Symbol,
        work: &FieldWork,
        limits: SymbolicMatrixLimits,
    ) -> Result<Vec<(Expr, usize)>, SymbolicMatrixError> {
        let mut roots = Vec::new();
        let factor_limits = MultivariateFactorizationLimits {
            max_input_terms: limits.max_polynomial_terms,
            max_recombination_subsets: work.remaining(),
            ..MultivariateFactorizationLimits::default()
        };
        let mut insert_roots = |factor: &Polynomial, multiplicity, certified_factor| {
            let mut coefficients = Vec::new();
            for (power, coefficient) in split_variable::<u32>(factor, variable)? {
                crate::check_cancelled()?;
                coefficients.resize(power as usize, Expr::integer(0));
                coefficients.push(coefficient.to_expr());
            }
            let degree = coefficients.len() - 1;
            if degree != 0 {
                let values = if let Some(radicals) = radical_roots(&coefficients) {
                    radicals
                } else if certified_factor
                    && let Ok(univariate) =
                        UniPolynomial::from_polynomial(factor, variable, self.rows)
                {
                    conjugates(univariate.coefficients())?
                        .into_iter()
                        .map(|root| (root, 1))
                        .collect()
                } else {
                    return Err(SymbolicMatrixError::EigenvaluesUnavailable { degree });
                };
                for (value, local) in values {
                    let value = work.expressions().lower(value)?;
                    roots.push((value, multiplicity * local));
                }
            }
            Ok::<_, SymbolicMatrixError>(())
        };
        match factor_multivariate_polynomial_with_limits(polynomial, factor_limits)? {
            MultivariateFactorizationOutcome::Complete(factorization) => {
                for factor in factorization.factors() {
                    crate::check_cancelled()?;
                    insert_roots(factor.polynomial(), factor.multiplicity() as usize, true)?;
                }
            }
            MultivariateFactorizationOutcome::ResourceExhausted(_) => {
                insert_roots(polynomial, 1, false)?
            }
            MultivariateFactorizationOutcome::Zero => {
                unreachable!("characteristic polynomial has a nonzero leading term")
            }
        }
        Ok(roots)
    }

    /// Returns exact `(eigenvalue, algebraic multiplicity, eigenspace basis)` triples.
    ///
    /// Rational matrices admit indexed algebraic roots. Symbolic matrices require
    /// eigenvalues in a rational-function field with algebraic coefficients. Basis vectors are columns.
    pub fn eigenvectors(&self) -> Result<Vec<Eigenspace<Self>>, SymbolicMatrixError> {
        let limits = SymbolicMatrixLimits::default();
        self.ensure_square()?;
        self.ensure_limits(limits)?;
        check_determinant_dimension(self.rows, limits)?;
        if let Some(entries) = self.rational_entries()? {
            return self.rational_eigenvectors(&entries, limits);
        }
        let roots = self.eigenvalues_with_limits(&self.spectral_variable(), limits)?;
        Self::split_field_spectrum(&roots, limits)?
            .into_iter()
            .map(|(root, multiplicity)| {
                let basis = self
                    .shift_by(&root, limits)?
                    .nullspace_with_limits(limits)?;
                Ok((root, multiplicity, basis))
            })
            .collect()
    }

    fn rational_eigenvectors(
        &self,
        entries: &[RationalEntry<'_>],
        limits: SymbolicMatrixLimits,
    ) -> Result<Vec<Eigenspace<Self>>, SymbolicMatrixError> {
        let mut work = FieldWork::new(limits);
        let mut result = Vec::new();
        for space in rational_eigenspaces(self.rows, entries, &mut work)? {
            for root in space.roots {
                crate::check_cancelled()?;
                let basis = space
                    .basis
                    .iter()
                    .map(|vector| {
                        let entries = vector
                            .iter()
                            .enumerate()
                            .filter(|(_, value)| !value.is_zero())
                            .map(|(row, value)| (row, 0, embed(value, &root)));
                        Self::from_decomposition_entries(
                            self.rows,
                            1,
                            entries,
                            &self.domain_conditions,
                            limits,
                        )
                    })
                    .collect::<Result<_, _>>()?;
                let root = root.with_conditions(self.domain_conditions.iter().cloned());
                check_expression(&root, limits)?;
                result.push((root, space.multiplicity, basis));
            }
        }
        result.sort_unstable_by(|lhs, rhs| lhs.0.cmp(&rhs.0));
        Ok(result)
    }

    pub(super) fn spectral_variable(&self) -> Symbol {
        self.fresh_matrix_variable()
    }

    pub(super) fn split_field_spectrum(
        roots: &[(Expr, usize)],
        limits: SymbolicMatrixLimits,
    ) -> Result<Vec<(Expr, usize)>, SymbolicMatrixError> {
        let mut work = FieldWork::from_exprs(roots.iter().map(|(root, _)| root), limits)?;
        let mut spectrum = BTreeMap::<Expr, (usize, BTreeSet<DomainCondition>)>::new();
        for (root, multiplicity) in roots {
            let canonical = match work.parse(root) {
                Ok(value) => work.expressions().convert(&value)?,
                Err(SymbolicMatrixError::RationalFunction(
                    RationalFunctionError::UnsupportedExpression(_),
                )) => {
                    return Err(SymbolicMatrixError::JordanEigenvaluesOutsideField);
                }
                Err(error) => return Err(error),
            };
            let (count, conditions) = spectrum.entry(canonical).or_default();
            *count += multiplicity;
            extend_conditions(conditions, root.domain_conditions(), limits)?;
        }
        Ok(spectrum
            .into_iter()
            .map(|(root, (count, conditions))| (root.with_conditions(conditions), count))
            .collect())
    }
}

// Factor in the selected number field, not Q[alpha]: treating alpha as
// transcendental can hide linear factors and their multiplicities.
fn algebraic_roots(
    input: &ExtPoly,
    work: &FieldWork,
) -> Result<Vec<(Expr, usize)>, SymbolicMatrixError> {
    let expressions = work.expressions();
    let limits = crate::math::FactorizationLimits {
        max_recombination_subsets: work.remaining(),
        ..Default::default()
    };
    let factorization = factor_over_extension_with_limits(input, limits)?;
    let mut roots = Vec::new();
    for (factor, multiplicity) in factorization.factors() {
        crate::check_cancelled()?;
        let degree = factor.degree().expect("nonzero factor");
        if degree == 1 {
            let root = factor.coefficient(0).neg().div(&factor.coefficient(1))?;
            roots.push((expressions.element(&root), *multiplicity as usize));
            continue;
        }
        let coefficients = (0..=degree)
            .map(|i| expressions.element(&factor.coefficient(i)))
            .collect::<Vec<_>>();
        let values = radical_roots(&coefficients)
            .ok_or(SymbolicMatrixError::EigenvaluesUnavailable { degree })?;
        roots.extend(
            values
                .into_iter()
                .map(|(root, count)| (root, count * *multiplicity as usize)),
        );
    }
    Ok(roots)
}
