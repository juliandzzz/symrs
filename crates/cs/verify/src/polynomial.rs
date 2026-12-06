use std::{borrow::Cow, cmp::Ordering, collections::BTreeMap};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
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
    constant_value(polynomial).map(|value| value.numer().cmp(&BigInt::ZERO))
}

/// Bounds the expansion of sparse exact polynomials in a verification operation.
#[derive(Clone, Copy, Debug)]
pub struct PolynomialLimits {
    max_terms: usize,
    max_steps: usize,
    max_degree: u64,
    max_coefficient_bits: u64,
}

impl PolynomialLimits {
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
}

impl Default for PolynomialLimits {
    fn default() -> Self {
        Self::new(4096, 1_000_000, 128, 4096)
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
            remaining: limits.max_steps,
        }
    }

    pub(crate) fn charge(&mut self, n: usize) -> Result<(), ExpansionError> {
        self.remaining = self
            .remaining
            .checked_sub(n)
            .ok_or(ExpansionError::Limit(PolynomialResource::Steps))?;
        Ok(())
    }

    pub(crate) fn validate(&mut self, polynomial: &Polynomial) -> Result<(), ExpansionError> {
        if polynomial.term_count() > self.limits.max_terms {
            return Err(ExpansionError::Limit(PolynomialResource::Terms));
        }
        self.charge(
            polynomial
                .term_count()
                .max(1)
                .saturating_mul(polynomial.variables().len().max(1)),
        )?;
        for (powers, value) in polynomial.terms() {
            if powers.iter().map(|&power| u64::from(power)).sum::<u64>() > self.limits.max_degree {
                return Err(ExpansionError::Limit(PolynomialResource::Degree));
            }
            if value.numer().bits().max(value.denom().bits()) > self.limits.max_coefficient_bits {
                return Err(ExpansionError::Limit(PolynomialResource::CoefficientBits));
            }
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
        if powers.iter().map(|&power| u64::from(power)).sum::<u64>() > self.limits.max_degree {
            return Err(ExpansionError::Limit(PolynomialResource::Degree));
        }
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
        self.charge(a.term_count().saturating_mul(b.term_count()).max(1))?;
        let product = a.mul(b)?;
        self.validate(&product)?;
        Ok(product)
    }

    pub(crate) fn pow(
        &mut self,
        base: &Polynomial,
        mut exponent: u32,
    ) -> Result<Polynomial, ExpansionError> {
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
