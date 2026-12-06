//! Sparse, positive Laurent arithmetic for exact exchange relations.

use std::borrow::Cow;
use std::collections::{BTreeMap, btree_map::Entry};
use std::sync::Arc;

use num_bigint::BigUint;
use num_traits::{One, Zero};

use super::{ClusterError, ClusterLimits};

/// A nonzero Laurent polynomial with exact positive integer coefficients.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct LaurentPolynomial(Arc<Terms>);

impl LaurentPolynomial {
    /// Iterates over `(exponents, coefficient)` in lexicographic exponent order.
    /// Negative exponents denote powers in the denominator.
    pub fn terms(&self) -> impl ExactSizeIterator<Item = (&[i32], &BigUint)> + '_ {
        self.0
            .iter()
            .map(|(powers, coefficient)| (powers.as_ref(), coefficient))
    }

    pub(super) fn initial_variables(rank: usize, dimension: usize) -> Vec<Self> {
        (0..rank)
            .map(|variable| {
                let mut exponents = vec![0; dimension];
                exponents[variable] = 1;
                Self(Arc::new(BTreeMap::from([(
                    exponents.into_boxed_slice(),
                    BigUint::one(),
                )])))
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
            remaining_work: limits.max_work,
        };
        let column: Vec<_> = column.collect();
        let mut sum = arithmetic.exchange_product(variables, &column, true)?;
        let negative = arithmetic.exchange_product(variables, &column, false)?;
        arithmetic.charge(negative.len())?;
        for (powers, coefficient) in negative {
            arithmetic.accumulate(&mut sum, powers, coefficient)?;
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
        debug_assert_eq!(terms.len(), self.0.len());
        Self(Arc::new(terms))
    }
}

/// Finite, canonical support; keys have the same dimension within each seed.
type Terms = BTreeMap<Box<[i32]>, BigUint>;

struct BoundedArithmetic {
    limits: ClusterLimits,
    remaining_work: usize,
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
        let mut product = Terms::new();
        self.accumulate(&mut product, exponents.into_boxed_slice(), BigUint::one())?;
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
        let mut product = Terms::new();
        for (a, x) in left {
            self.charge(right.len())?;
            for (b, y) in right {
                let exponent = combine_exponents(a, b, i32::checked_add)?;
                self.accumulate(&mut product, exponent, x * y)?;
            }
        }
        Ok(product)
    }

    fn divide_exact(
        &mut self,
        mut remainder: Terms,
        divisor: &Terms,
    ) -> Result<Terms, ClusterError> {
        let mut quotient = Terms::new();
        let (divisor_power, divisor_leading) = divisor
            .last_key_value()
            .expect("cluster variables are nonzero");
        // The coordinatewise valuation is additive, bounding division below in Laurent space.
        let floor = combine_exponents(
            &valuation(&remainder),
            &valuation(divisor),
            i32::checked_sub,
        )?;
        while let Some((powers, leading)) = remainder.last_key_value() {
            self.charge(divisor.len())?;
            let exponent = combine_exponents(powers, divisor_power, i32::checked_sub)?;
            let coefficient = leading / divisor_leading;
            if coefficient.is_zero()
                || &coefficient * divisor_leading != *leading
                || exponent.iter().zip(&floor).any(|(e, lower)| e < lower)
            {
                return Err(ClusterError::NonPositiveLaurentQuotient);
            }
            // A positive exact quotient never needs a negative intermediate coefficient.
            for (divisor_exponents, divisor_coefficient) in divisor {
                let term = combine_exponents(&exponent, divisor_exponents, i32::checked_add)?;
                let subtrahend = &coefficient * divisor_coefficient;
                let Entry::Occupied(mut entry) = remainder.entry(term) else {
                    return Err(ClusterError::NonPositiveLaurentQuotient);
                };
                match entry.get().cmp(&subtrahend) {
                    std::cmp::Ordering::Less => {
                        return Err(ClusterError::NonPositiveLaurentQuotient);
                    }
                    std::cmp::Ordering::Equal => {
                        entry.remove();
                    }
                    std::cmp::Ordering::Greater => *entry.get_mut() -= subtrahend,
                }
            }
            self.accumulate(&mut quotient, exponent, coefficient)?;
        }
        Ok(quotient)
    }

    fn accumulate(
        &self,
        terms: &mut Terms,
        powers: Box<[i32]>,
        addition: BigUint,
    ) -> Result<(), ClusterError> {
        let term_count = terms.len();
        let coefficient = match terms.entry(powers) {
            Entry::Occupied(entry) => {
                let coefficient = entry.into_mut();
                *coefficient += addition;
                coefficient
            }
            Entry::Vacant(entry) => {
                let limit = self.limits.max_terms;
                if term_count >= limit {
                    return Err(ClusterError::TermLimitExceeded { limit });
                }
                entry.insert(addition)
            }
        };
        let limit = self.limits.max_coefficient_bits;
        if coefficient.bits() > limit {
            return Err(ClusterError::CoefficientLimitExceeded { limit });
        }
        Ok(())
    }

    fn charge(&mut self, operations: usize) -> Result<(), ClusterError> {
        self.remaining_work =
            self.remaining_work
                .checked_sub(operations)
                .ok_or(ClusterError::WorkLimitExceeded {
                    limit: self.limits.max_work,
                })?;
        Ok(())
    }
}

fn valuation(terms: &Terms) -> Vec<i32> {
    let mut keys = terms.keys();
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
