//! Sparse univariate arithmetic over the remaining parameter ring.

use std::collections::{BTreeMap, btree_map::Entry};

use symrs_algebra::polynomial::{Monomial, Polynomial};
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
        let Ok(index) = polynomial.variables().binary_search(variable) else {
            return Ok(Self::constant(polynomial.clone()));
        };
        let mut variables = polynomial.variables().to_vec();
        variables.remove(index);
        let mut coefficients = BTreeMap::<u64, Polynomial>::new();
        for (powers, scalar) in polynomial {
            let degree = u64::from(powers[index]);
            let coefficient = coefficients.entry(degree).or_insert_with(|| Polynomial {
                variables: variables.clone(),
                terms: BTreeMap::new(),
            });
            let mut powers = powers.to_vec();
            powers.remove(index);
            coefficient
                .terms
                .insert(Monomial(powers.into_boxed_slice()), scalar.clone());
        }
        Ok(Self(coefficients))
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
        mut self,
        divisor: &Self,
        budget: &mut Budget,
    ) -> Result<Self, LogicError> {
        let (&divisor_degree, divisor_lc) = divisor.0.last_key_value().expect("nonzero divisor");
        if divisor_degree == 0 {
            return Ok(Self::default());
        }
        while let Some((&degree, _)) = self.0.last_key_value() {
            if degree < divisor_degree {
                break;
            }
            budget.tick()?;
            let leading = self.pop_leading().expect("nonempty remainder");
            for coefficient in self.0.values_mut() {
                *coefficient = multiply(coefficient, divisor_lc, budget)?;
            }
            let shift = degree - divisor_degree;
            for (&power, coefficient) in divisor.0.range(..divisor_degree) {
                let product = multiply(&leading, coefficient, budget)?;
                self.accumulate(power + shift, product, true, budget)?;
            }
            self.check_size(budget)?;
        }
        Ok(self)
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
                let product = multiply(left_coeff, right_coeff, budget)?;
                // Both inputs have degree below the modulus degree, which is at most u32::MAX.
                result.accumulate(left_degree + right_degree, product, false, budget)?;
            }
        }
        result.check_size(budget)?;
        result.pseudo_remainder(modulus, budget)
    }

    fn accumulate(
        &mut self,
        degree: u64,
        value: Polynomial,
        subtract: bool,
        budget: &mut Budget,
    ) -> Result<(), LogicError> {
        budget.nodes(self.0.len().saturating_add(1))?;
        match self.0.entry(degree) {
            Entry::Vacant(slot) => {
                if subtract {
                    charge_polynomial(&value, budget)?;
                    slot.insert(-value);
                } else {
                    slot.insert(value);
                }
            }
            Entry::Occupied(mut slot) => {
                let left = slot.get();
                charge_polynomial(left, budget)?;
                charge_polynomial(&value, budget)?;
                budget.nodes(left.term_count().saturating_add(value.term_count()))?;
                let result = if subtract { left - value } else { left + value };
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

fn multiply(
    left: &Polynomial,
    right: &Polynomial,
    budget: &mut Budget,
) -> Result<Polynomial, LogicError> {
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
    )?;
    left.mul(right)
        .map_err(|_| LogicError::LimitExceeded("ACF polynomial exponent"))
}
