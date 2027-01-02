//! Sparse, positive Laurent arithmetic for exact exchange relations.

use std::borrow::Cow;
use std::sync::Arc;

use num_bigint::BigUint;
use num_traits::One;
use symrs_algebra::polynomial::SparseLaurent;

use super::{ClusterError, ClusterLimits};

/// A nonzero Laurent polynomial with exact positive integer coefficients.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct LaurentPolynomial(Arc<Terms>);

impl LaurentPolynomial {
    /// Iterates over `(exponents, coefficient)` in lexicographic exponent order.
    /// Negative exponents denote powers in the denominator.
    pub fn terms(&self) -> impl ExactSizeIterator<Item = (&[i32], &BigUint)> + '_ {
        self.0
            .terms()
            .map(|(powers, coefficient)| (powers.as_ref(), coefficient))
    }

    pub(super) fn initial_variables(rank: usize, dimension: usize) -> Vec<Self> {
        (0..rank)
            .map(|variable| {
                let mut exponents = vec![0; dimension];
                exponents[variable] = 1;
                Self(Arc::new(Terms::monomial(
                    exponents.into_boxed_slice(),
                    BigUint::one(),
                )))
            })
            .collect()
    }

    pub(super) fn exchange(
        variables: &[Self],
        column: impl Iterator<Item = i32>,
        direction: usize,
        limits: ClusterLimits,
    ) -> Result<Self, ClusterError> {
        let mut arithmetic = BoundedArithmetic {
            limits,
            work: symrs_core::WorkGuard::with_limit(Some(limits.max_work)),
        };
        let column: Vec<_> = column.collect();
        let mut sum = arithmetic.exchange_product(variables, &column, true)?;
        let negative = arithmetic.exchange_product(variables, &column, false)?;
        arithmetic.charge(negative.terms().len())?;
        for (powers, coefficient) in negative {
            sum.try_add_term(powers, coefficient, check_term(limits))?;
        }
        let updated = arithmetic.divide_exact(sum, &variables[direction].0)?;
        Ok(Self(Arc::new(updated)))
    }

    pub(super) fn specialize_principal(&self, rank: usize) -> Self {
        // Homogeneity under deg(y_j) = -b_j determines the x powers from the y powers.
        let terms: Terms = self
            .terms()
            .map(|(powers, coefficient)| (powers[rank..].into(), coefficient.clone()))
            .collect();
        debug_assert_eq!(terms.terms().len(), self.0.terms().len());
        Self(Arc::new(terms))
    }
}

/// Finite, canonical support; keys have the same dimension within each seed.
type Terms = SparseLaurent<Box<[i32]>, BigUint>;

struct BoundedArithmetic {
    limits: ClusterLimits,
    work: symrs_core::WorkGuard,
}

impl BoundedArithmetic {
    fn exchange_product(
        &mut self,
        variables: &[LaurentPolynomial],
        column: &[i32],
        positive: bool,
    ) -> Result<Terms, ClusterError> {
        let power = |entry: i32| {
            if (entry > 0) == positive {
                entry.unsigned_abs()
            } else {
                0
            }
        };
        let rank = variables.len();
        let mut exponents = vec![0; column.len()];
        for (exponent, &entry) in exponents[rank..].iter_mut().zip(&column[rank..]) {
            *exponent = i32::try_from(power(entry)).map_err(|_| ClusterError::IntegerOverflow)?;
        }
        let mut product = Terms::default();
        product.try_add_term(
            exponents.into_boxed_slice(),
            BigUint::one(),
            check_term(self.limits),
        )?;
        for (variable, &entry) in variables.iter().zip(column) {
            product = self.multiply_power(product, &variable.0, power(entry))?;
        }
        Ok(product)
    }

    fn multiply_power(
        &mut self,
        mut product: Terms,
        factor: &Terms,
        mut power: u32,
    ) -> Result<Terms, ClusterError> {
        let mut factor = Cow::Borrowed(factor);
        while power != 0 {
            crate::check_cancelled()?;
            if power & 1 != 0 {
                product = self.multiply(&product, &factor)?;
            }
            power >>= 1;
            if power != 0 {
                factor = Cow::Owned(self.multiply(&factor, &factor)?);
            }
        }
        Ok(product)
    }

    fn multiply(&mut self, left: &Terms, right: &Terms) -> Result<Terms, ClusterError> {
        let limits = self.limits;
        let mut product = Terms::default();
        product.try_add_product(
            left,
            right,
            |work| self.charge(work),
            |a, b| combine_exponents(a, b, i32::checked_add),
            |x, y| x * y,
            check_term(limits),
        )?;
        Ok(product)
    }

    fn divide_exact(&mut self, dividend: Terms, divisor: &Terms) -> Result<Terms, ClusterError> {
        let limits = self.limits;
        let floor =
            combine_exponents(&valuation(&dividend), &valuation(divisor), i32::checked_sub)?;
        dividend
            .try_divide_exact(
                divisor,
                |powers, head| {
                    self.charge(divisor.terms().len())?;
                    let shift = combine_exponents(powers, head, i32::checked_sub)?;
                    if shift.iter().zip(&floor).any(|(e, lower)| e < lower) {
                        return Err(ClusterError::NonPositiveLaurentQuotient);
                    }
                    Ok(shift)
                },
                |a, b| combine_exponents(a, b, i32::checked_add),
                check_term(limits),
            )?
            .ok_or(ClusterError::NonPositiveLaurentQuotient)
    }

    fn charge(&mut self, operations: usize) -> Result<(), ClusterError> {
        self.work
            .charge(operations)
            .map_err(|error| error.into_error(|limit| ClusterError::WorkLimitExceeded { limit }))
    }
}

fn check_term(limits: ClusterLimits) -> impl Fn(usize, &BigUint) -> Result<(), ClusterError> {
    move |count, coefficient| {
        crate::check_cancelled()?;
        if count > limits.max_terms {
            return Err(ClusterError::TermLimitExceeded {
                limit: limits.max_terms,
            });
        }
        if coefficient.bits() > limits.max_coefficient_bits {
            return Err(ClusterError::CoefficientLimitExceeded {
                limit: limits.max_coefficient_bits,
            });
        }
        Ok(())
    }
}

fn valuation(terms: &Terms) -> Vec<i32> {
    let mut keys = terms.as_map().keys();
    let mut minima = keys.next().expect("nonzero Laurent polynomial").to_vec();
    for powers in keys {
        for (minimum, &power) in minima.iter_mut().zip(powers.iter()) {
            *minimum = (*minimum).min(power);
        }
    }
    minima
}

fn combine_exponents(
    left: &[i32],
    right: &[i32],
    operation: fn(i32, i32) -> Option<i32>,
) -> Result<Box<[i32]>, ClusterError> {
    left.iter()
        .zip(right)
        .map(|(&a, &b)| operation(a, b).ok_or(ClusterError::IntegerOverflow))
        .collect()
}
