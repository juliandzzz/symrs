use std::{borrow::Cow, cmp::Ordering, collections::BTreeMap};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::{Expr, Polynomial, Symbol};
use symrs_algebra::PolynomialError;
use thiserror::Error;

pub(crate) fn constant_value(polynomial: &Polynomial) -> Option<Cow<'_, BigRational>> {
    let mut terms = polynomial.terms();
    match terms.next() {
        None => Some(Cow::Owned(BigRational::zero())),
        Some((powers, coefficient))
            if powers.iter().all(|&power| power == 0) && terms.next().is_none() =>
        {
            Some(Cow::Borrowed(coefficient))
        }
        Some(_) => None,
    }
}

pub(crate) fn constant_sign(polynomial: &Polynomial) -> Option<Ordering> {
    let value = constant_value(polynomial)?;
    let sign = value.numer().cmp(&BigInt::ZERO);
    Some(if value.denom().is_negative() {
        sign.reverse()
    } else {
        sign
    })
}

pub(crate) const UNBOUNDED_IDEAL: symrs_algebra::ideal::ideals::ModuleIdealLimits =
    symrs_algebra::ideal::ideals::ModuleIdealLimits {
        groebner: symrs_algebra::GroebnerLimits {
            max_generators: usize::MAX,
            max_variables: usize::MAX,
            max_critical_pairs: usize::MAX,
            max_reduction_steps: usize::MAX,
            max_terms_per_polynomial: usize::MAX,
            max_total_basis_terms: usize::MAX,
            max_matrix_terms: usize::MAX,
            max_coefficient_bits: u64::MAX,
        },
        sparse_matrix: symrs_algebra::SparseMatrixLimits {
            max_rows: usize::MAX,
            max_columns: usize::MAX,
            max_nonzeros: usize::MAX,
            max_input_entries: usize::MAX,
            max_field_operations: usize::MAX,
            max_dense_entries: usize::MAX,
        },
        max_univariate_syzygy_degree: usize::MAX,
    };

/// Bounds the expansion of sparse exact polynomials in a verification operation.
#[derive(Clone, Copy, Debug)]
pub struct PolynomialLimits {
    max_terms: usize,
    max_steps: usize,
    max_degree: u64,
    max_coefficient_bits: u64,
}

impl PolynomialLimits {
    pub(crate) const fn max_steps(&self) -> usize {
        self.max_steps
    }

    /// Removes work budgets; representational limits and cancellation still apply.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self::new(usize::MAX, usize::MAX, u64::MAX, u64::MAX)
    }

    pub const fn new(
        max_terms: usize,
        max_steps: usize,
        max_degree: u64,
        max_coefficient_bits: u64,
    ) -> Self {
        Self {
            max_terms,
            max_steps,
            max_degree,
            max_coefficient_bits,
        }
    }

    #[must_use]
    pub const fn with_max_steps(mut self, max_steps: usize) -> Self {
        self.max_steps = max_steps;
        self
    }

    #[must_use]
    pub const fn with_max_terms(mut self, value: usize) -> Self {
        self.max_terms = value;
        self
    }

    #[must_use]
    pub const fn with_max_degree(mut self, value: u64) -> Self {
        self.max_degree = value;
        self
    }

    #[must_use]
    pub const fn with_max_coefficient_bits(mut self, value: u64) -> Self {
        self.max_coefficient_bits = value;
        self
    }
}

impl Default for PolynomialLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PolynomialResource {
    Terms,
    Steps,
    Degree,
    CoefficientBits,
}

#[derive(Debug, Error)]
pub enum ExpansionError {
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    #[error("polynomial expansion exhausted {0:?}")]
    Limit(PolynomialResource),
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
}

pub(crate) struct Work {
    limits: PolynomialLimits,
    remaining: usize,
}

impl Work {
    pub(crate) fn new(limits: PolynomialLimits) -> Self {
        Self {
            limits,
            remaining: limits.max_steps(),
        }
    }

    pub(crate) fn charge(&mut self, n: usize) -> Result<(), ExpansionError> {
        symrs_core::check_cancelled()?;
        self.remaining = self
            .remaining
            .checked_sub(n)
            .ok_or(ExpansionError::Limit(PolynomialResource::Steps))?;
        Ok(())
    }

    pub(crate) fn check_coefficient(&self, value: &BigRational) -> Result<(), ExpansionError> {
        symrs_core::check_cancelled()?;
        if value.numer().bits().max(value.denom().bits()) > self.limits.max_coefficient_bits {
            return Err(ExpansionError::Limit(PolynomialResource::CoefficientBits));
        }
        Ok(())
    }

    fn check_degree(&self, powers: &[u32]) -> Result<(), ExpansionError> {
        if powers
            .iter()
            .try_fold(self.limits.max_degree, |remaining, &power| {
                remaining.checked_sub(u64::from(power))
            })
            .is_none()
        {
            return Err(ExpansionError::Limit(PolynomialResource::Degree));
        }
        Ok(())
    }

    pub(crate) fn check_term_count(&self, count: usize) -> Result<(), ExpansionError> {
        if count > self.limits.max_terms {
            return Err(ExpansionError::Limit(PolynomialResource::Terms));
        }
        Ok(())
    }

    pub(crate) fn validate(&mut self, polynomial: &Polynomial) -> Result<(), ExpansionError> {
        symrs_core::check_cancelled()?;
        self.check_term_count(polynomial.term_count())?;
        self.charge(
            polynomial
                .term_count()
                .max(1)
                .checked_mul(polynomial.variables().len().max(1))
                .ok_or(ExpansionError::Limit(PolynomialResource::Steps))?,
        )?;
        for (powers, value) in polynomial.terms() {
            self.check_degree(powers)?;
            self.check_coefficient(value)?;
        }
        Ok(())
    }

    pub(crate) fn compose(
        &mut self,
        polynomial: &Polynomial,
        map: &BTreeMap<Symbol, Polynomial>,
    ) -> Result<Polynomial, ExpansionError> {
        self.validate(polynomial)?;
        let mut powers = BTreeMap::new();
        let mut sum = Polynomial::zero();
        for (exponents, coefficient) in polynomial.terms() {
            let mut product = self.constant(coefficient.clone())?;
            for (variable, &power) in polynomial.variables().iter().zip(exponents) {
                if power == 0 {
                    continue;
                }
                let factor = match powers.entry((variable, power)) {
                    std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                    std::collections::btree_map::Entry::Vacant(entry) => {
                        let factor = if let Some(replacement) = map.get(variable) {
                            self.validate(replacement)?;
                            self.pow(replacement, power)?
                        } else {
                            self.monomial(std::slice::from_ref(variable), &[power])?
                        };
                        entry.insert(factor)
                    }
                };
                product = self.mul(&product, factor)?;
            }
            sum = self.add(&sum, &product)?;
        }
        Ok(sum)
    }

    pub(crate) fn monomial(
        &mut self,
        variables: &[Symbol],
        powers: &[u32],
    ) -> Result<Polynomial, ExpansionError> {
        self.charge(variables.len().max(1))?;
        self.check_degree(powers)?;
        let expr = Expr::mul(
            variables
                .iter()
                .zip(powers)
                .filter(|&(_, &power)| power != 0)
                .map(|(symbol, &power)| {
                    Expr::pow(Expr::symbol(symbol.name()), power)
                        .expect("positive power of a symbol")
                }),
        );
        let result = Polynomial::from_expr(&expr)?;
        self.validate(&result)?;
        Ok(result)
    }

    pub(crate) fn add(
        &mut self,
        a: &Polynomial,
        b: &Polynomial,
    ) -> Result<Polynomial, ExpansionError> {
        symrs_core::check_cancelled()?;
        let sum = a + b;
        self.validate(&sum)?;
        Ok(sum)
    }

    pub(crate) fn sub(
        &mut self,
        a: &Polynomial,
        b: &Polynomial,
    ) -> Result<Polynomial, ExpansionError> {
        let neg = self.scale(b, -BigRational::one())?;
        self.add(a, &neg)
    }

    pub(crate) fn scale(
        &mut self,
        p: &Polynomial,
        c: BigRational,
    ) -> Result<Polynomial, ExpansionError> {
        let c = self.constant(c)?;
        self.mul(p, &c)
    }

    pub(crate) fn constant(&mut self, c: BigRational) -> Result<Polynomial, ExpansionError> {
        let p = Polynomial::from_expr(&Expr::from_normalized_rational(c))?;
        self.validate(&p)?;
        Ok(p)
    }

    pub(crate) fn mul(
        &mut self,
        a: &Polynomial,
        b: &Polynomial,
    ) -> Result<Polynomial, ExpansionError> {
        let products = a
            .term_count()
            .checked_mul(b.term_count())
            .ok_or(ExpansionError::Limit(PolynomialResource::Steps))?;
        self.charge(products.max(1))?;
        let product = a.mul(b)?;
        self.validate(&product)?;
        Ok(product)
    }

    pub(crate) fn pow(
        &mut self,
        base: &Polynomial,
        mut exponent: u32,
    ) -> Result<Polynomial, ExpansionError> {
        symrs_core::check_cancelled()?;
        let mut result = Polynomial::one();
        let mut factor = base.clone();
        while exponent != 0 {
            if exponent % 2 == 1 {
                result = self.mul(&result, &factor)?;
            }
            exponent /= 2;
            if exponent != 0 {
                factor = self.mul(&factor, &factor)?;
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{p, pow, v};

    #[test]
    fn degree_and_coefficient_limits_are_independent_and_cancellable() {
        let high_degree = p(pow(v("x"), 65_537));
        let large = BigRational::from_integer(BigInt::one() << 65_537usize);
        let mut work = Work::new(PolynomialLimits::default());
        work.validate(&high_degree).unwrap();
        work.check_coefficient(&large).unwrap();
        const LIMITS: PolynomialLimits = PolynomialLimits::unbounded();
        let mut small = Work::new(LIMITS.with_max_degree(128).with_max_coefficient_bits(4096));
        assert!(matches!(
            small.validate(&high_degree),
            Err(ExpansionError::Limit(PolynomialResource::Degree))
        ));
        assert!(matches!(
            small.check_coefficient(&large),
            Err(ExpansionError::Limit(PolynomialResource::CoefficientBits))
        ));
        let mut unrestricted = Work::new(LIMITS);
        unrestricted.validate(&high_degree).unwrap();
        unrestricted.constant(large).unwrap();
        let token = symrs_core::CancellationToken::new();
        token.cancel();
        symrs_core::with_cancellation(&token, || {
            assert!(matches!(
                unrestricted.charge(0),
                Err(ExpansionError::Cancelled(_))
            ))
        });
    }
}
