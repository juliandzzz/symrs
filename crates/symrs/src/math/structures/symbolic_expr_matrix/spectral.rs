use std::collections::{BTreeMap, BTreeSet};

use symrs_algebra::UniPolynomial;

use super::determinant::{check_determinant_dimension, conditions_contain_symbol};
use super::field::FieldWork;
use super::number_field::{RationalEntry, conjugates, embed, rational_eigenspaces};
use super::{
    SymbolicExprMatrix, SymbolicMatrixError, SymbolicMatrixLimits, SymbolicMatrixResource,
    check_expression, extend_conditions, resource_limit,
};
use crate::math::reasoning::radical_roots::radical_roots;
use crate::multivariate_factorization::{
    MultivariateFactorizationLimits, MultivariateFactorizationOutcome,
    factor_multivariate_polynomial_with_limits,
};
use crate::{DomainCondition, Expr, Polynomial, RationalFunctionError, Symbol};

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
            let characteristic =
                self.characteristic_rational_function(variable, &mut work, limits)?;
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
            let mut insert_roots = |factor: &Polynomial, multiplicity, certified_factor| {
                let coefficients = coefficients(factor, variable);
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
                        let value = value.with_conditions(self.domain_conditions.iter().cloned());
                        *roots.entry(value).or_default() += multiplicity * local;
                    }
                }
                Ok::<_, SymbolicMatrixError>(())
            };
            match factor_multivariate_polynomial_with_limits(polynomial, factor_limits)? {
                MultivariateFactorizationOutcome::Complete(factorization) => {
                    for factor in factorization.factors() {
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

    /// Returns exact `(eigenvalue, algebraic multiplicity, eigenspace basis)` triples.
    ///
    /// Rational matrices admit indexed algebraic roots. Symbolic matrices require
    /// eigenvalues in the rational-function field. Basis vectors are columns.
    pub fn eigenvectors(&self) -> Result<Vec<Eigenspace<Self>>, SymbolicMatrixError> {
        let limits = SymbolicMatrixLimits::default();
        self.ensure_square()?;
        self.ensure_limits(limits)?;
        check_determinant_dimension(self.rows, limits)?;
        if let Some(entries) = self.rational_entries() {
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
        let symbols: BTreeSet<_> = self
            .iter_stored()
            .flat_map(|(_, _, entry)| entry.free_symbols_iter().cloned())
            .collect();
        // The temporary variable must be fresh in both values and stored guards.
        (0..)
            .map(|index| Symbol::new(format!("__matrix_lambda_{index}")))
            .find(|symbol| {
                !symbols.contains(symbol)
                    && !conditions_contain_symbol(&self.domain_conditions, symbol)
            })
            .expect("a finite matrix has finitely many symbols")
    }

    pub(super) fn split_field_spectrum(
        roots: &[(Expr, usize)],
        limits: SymbolicMatrixLimits,
    ) -> Result<Vec<(Expr, usize)>, SymbolicMatrixError> {
        let mut work = FieldWork::new(limits);
        let mut spectrum = BTreeMap::<Expr, (usize, BTreeSet<DomainCondition>)>::new();
        for (root, multiplicity) in roots {
            let canonical = match work.parse(root) {
                Ok(value) => value.to_expr()?,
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
