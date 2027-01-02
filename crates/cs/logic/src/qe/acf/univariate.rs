//! Sparse univariate arithmetic over the remaining parameter ring.

use std::collections::{BTreeMap, btree_map::Entry};

use symrs_algebra::parametric::sparse::{self, PseudoRemainderError, PseudoRemainderWork};
use symrs_algebra::{Polynomial, PolynomialError};
use symrs_core::Symbol;

use crate::{Budget, LogicError};

#[derive(Default)]
pub(super) struct Univariate(BTreeMap<u64, Polynomial>);

impl Univariate {
    pub(super) fn split(
        polynomial: &Polynomial,
        variable: &Symbol,
        budget: &mut Budget,
    ) -> Result<Self, LogicError> {
        charge_polynomial(polynomial, budget)?;
        Ok(Self(sparse::split_variable(polynomial, variable)?))
    }

    pub(super) fn degree(&self) -> Option<u64> {
        self.0.last_key_value().map(|(&degree, _)| degree)
    }

    pub(super) fn leading(&self) -> Option<&Polynomial> {
        self.0.last_key_value().map(|(_, leading)| leading)
    }

    pub(super) fn pop_leading(&mut self) -> Option<Polynomial> {
        self.0.pop_last().map(|(_, leading)| leading)
    }

    pub(super) fn coefficients(&self) -> impl Iterator<Item = &Polynomial> {
        self.0.values()
    }

    pub(super) fn into_coefficients(self) -> impl Iterator<Item = Polynomial> {
        self.0.into_values()
    }

    pub(super) fn try_clone(&self, budget: &mut Budget) -> Result<Self, LogicError> {
        for coefficient in self.coefficients() {
            charge_polynomial(coefficient, budget)?;
        }
        Ok(Self(self.0.clone()))
    }

    /// Each elimination step scales by the divisor LC, then cancels one term.
    /// Specialization commutes up to a nonzero factor where the divisor LC is nonzero.
    pub(super) fn pseudo_remainder(
        self,
        divisor: &Self,
        budget: &mut Budget,
    ) -> Result<Self, LogicError> {
        sparse::pseudo_remainder(self.0, &divisor.0, |event| match event {
            PseudoRemainderWork::Step { .. } => budget.tick(),
            PseudoRemainderWork::Multiply { left, right } => charge_product(left, right, budget),
            PseudoRemainderWork::Subtract {
                coefficients,
                previous,
                product,
            } => {
                budget.nodes(coefficients.saturating_add(1))?;
                charge_polynomial(product, budget)?;
                if let Some(left) = previous {
                    charge_polynomial(left, budget)?;
                    budget.nodes(left.term_count().saturating_add(product.term_count()))?;
                }
                Ok(())
            }
            PseudoRemainderWork::Reduced {
                coefficients,
                terms,
            } => {
                budget.charge(coefficients)?;
                budget.nodes(coefficients.saturating_add(terms))
            }
        })
        .map(Self)
        .map_err(|error| match error {
            PseudoRemainderError::Meter(error) => error,
            PseudoRemainderError::Cancelled(error) => error.into(),
            PseudoRemainderError::Polynomial(error) => product_error(error),
            PseudoRemainderError::TermCountOverflow => LogicError::LimitExceeded("structure size"),
            PseudoRemainderError::ZeroDivisor => LogicError::CertificateFailure("zero ACF divisor"),
        })
    }

    /// Returns H^degree modulo the divisor, up to a fiberwise nonzero scalar,
    /// where H is the product of the supplied factors.
    pub(super) fn inequation_power_remainder(
        &self,
        degree: u64,
        factors: &[Self],
        budget: &mut Budget,
    ) -> Result<Self, LogicError> {
        let mut product = Self::constant(Polynomial::one());
        for factor in factors {
            let factor = factor.try_clone(budget)?.pseudo_remainder(self, budget)?;
            product = product.multiply_mod(&factor, self, budget)?;
            if product.0.is_empty() {
                return Ok(product);
            }
        }
        let mut exponent = degree;
        let mut result = Self::constant(Polynomial::one());
        while exponent != 0 {
            budget.tick()?;
            if exponent & 1 != 0 {
                result = result.multiply_mod(&product, self, budget)?;
            }
            exponent >>= 1;
            if exponent != 0 {
                product = product.multiply_mod(&product, self, budget)?;
            }
        }
        Ok(result)
    }

    fn constant(polynomial: Polynomial) -> Self {
        if polynomial.is_zero() {
            Self::default()
        } else {
            Self(BTreeMap::from([(0, polynomial)]))
        }
    }

    fn multiply_mod(
        &self,
        right: &Self,
        modulus: &Self,
        budget: &mut Budget,
    ) -> Result<Self, LogicError> {
        budget.charge(self.0.len().saturating_mul(right.0.len()))?;
        let mut result = Self::default();
        for (&left_degree, left_coeff) in &self.0 {
            for (&right_degree, right_coeff) in &right.0 {
                charge_product(left_coeff, right_coeff, budget)?;
                let product = left_coeff.mul(right_coeff).map_err(product_error)?;
                // Both inputs have degree below the modulus degree, which is at most u32::MAX.
                result.accumulate(left_degree + right_degree, product, budget)?;
            }
        }
        result.check_size(budget)?;
        result.pseudo_remainder(modulus, budget)
    }

    fn accumulate(
        &mut self,
        degree: u64,
        value: Polynomial,
        budget: &mut Budget,
    ) -> Result<(), LogicError> {
        budget.nodes(self.0.len().saturating_add(1))?;
        match self.0.entry(degree) {
            Entry::Vacant(slot) => {
                slot.insert(value);
            }
            Entry::Occupied(mut slot) => {
                let left = slot.get();
                charge_polynomial(left, budget)?;
                charge_polynomial(&value, budget)?;
                budget.nodes(left.term_count().saturating_add(value.term_count()))?;
                let result = left + value;
                if result.is_zero() {
                    slot.remove();
                } else {
                    slot.insert(result);
                }
            }
        }
        Ok(())
    }

    fn check_size(&self, budget: &mut Budget) -> Result<(), LogicError> {
        budget.charge(self.0.len())?;
        let size = self.coefficients().fold(self.0.len(), |size, coefficient| {
            size.saturating_add(coefficient.term_count())
        });
        budget.nodes(size)
    }
}

pub(super) fn charge_polynomial(
    polynomial: &Polynomial,
    budget: &mut Budget,
) -> Result<(), LogicError> {
    let size = polynomial
        .variables()
        .len()
        .saturating_add(polynomial.term_count());
    budget.nodes(size)?;
    budget.charge(size.saturating_add(1))?;
    budget.charge(
        polynomial
            .estimated_size_bytes()
            .div_ceil(size_of::<usize>()),
    )
}

fn product_error(error: PolynomialError) -> LogicError {
    match error {
        PolynomialError::Cancelled(error) => error.into(),
        _ => LogicError::LimitExceeded("ACF polynomial exponent"),
    }
}

fn charge_product(
    left: &Polynomial,
    right: &Polynomial,
    budget: &mut Budget,
) -> Result<(), LogicError> {
    let terms = left.term_count().saturating_mul(right.term_count());
    let variables = left
        .variables()
        .len()
        .saturating_add(right.variables().len());
    budget.nodes(terms.saturating_add(variables))?;
    budget.charge(terms.saturating_add(variables))?;
    let left_words = left.estimated_size_bytes().div_ceil(size_of::<usize>());
    let right_words = right.estimated_size_bytes().div_ceil(size_of::<usize>());
    budget.charge(
        left_words
            .saturating_mul(right.term_count())
            .saturating_add(right_words.saturating_mul(left.term_count())),
    )
}
