//! Exact Laurent polynomials and the Kauffman state sum.

use std::collections::{BTreeMap, btree_map::Entry};

use num_bigint::BigInt;
use num_traits::{One, Zero};

use crate::{Result, TopologyError};

use super::{KnotsLimits, LinkDiagram, check_limit};

/// A sparse Laurent polynomial over the integers with fixed variable order.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct LaurentPolynomial<const N: usize> {
    terms: BTreeMap<[i32; N], BigInt>,
}

impl<const N: usize> LaurentPolynomial<N> {
    /// Nonzero coefficients indexed by their exponent vectors.
    pub fn terms(&self) -> &BTreeMap<[i32; N], BigInt> {
        &self.terms
    }

    pub(super) fn add_term(&mut self, exponents: [i32; N], coefficient: BigInt) {
        if coefficient.is_zero() {
            return;
        }
        match self.terms.entry(exponents) {
            Entry::Vacant(slot) => {
                slot.insert(coefficient);
            }
            Entry::Occupied(mut slot) => {
                *slot.get_mut() += coefficient;
                if slot.get().is_zero() {
                    slot.remove();
                }
            }
        }
    }
}

impl LinkDiagram {
    /// Computes the Kauffman bracket in `A`, with `<unknot> = 1`.
    pub fn kauffman_bracket(&self, limits: KnotsLimits) -> Result<LaurentPolynomial<1>> {
        let states = self.checked_cube_size(limits)?;
        let crossings = self.crossing_count() as i32;
        let mut multiplicities = BTreeMap::new();
        for state in 0..states {
            let circles = self.resolve(state)?.circles() - 1;
            let a = crossings - 2 * state.count_ones() as i32;
            *multiplicities.entry((a, circles)).or_insert(0_usize) += 1;
        }
        let mut bracket = LaurentPolynomial::default();
        for ((a, circles), count) in multiplicities {
            check_limit(
                "polynomial terms",
                circles.saturating_add(1),
                limits.max_polynomial_terms,
            )?;
            let circles_i32 = i32::try_from(circles).map_err(|_| TopologyError::SizeOverflow)?;
            let degree = 2_i32
                .checked_mul(circles_i32)
                .ok_or(TopologyError::SizeOverflow)?;
            let mut coefficient = if circles.is_multiple_of(2) {
                BigInt::one()
            } else {
                -BigInt::one()
            };
            for k in 0..=circles {
                let exponent = i32::try_from(i64::from(a) + i64::from(degree) - 4 * k as i64)
                    .map_err(|_| TopologyError::SizeOverflow)?;
                bracket.add_term([exponent], &coefficient * count);
                check_limit(
                    "polynomial terms",
                    bracket.terms().len(),
                    limits.max_polynomial_terms,
                )?;
                coefficient *= circles - k;
                coefficient /= k + 1;
            }
        }
        Ok(bracket)
    }

    /// Writhe-normalized Jones polynomial in `t^(1/2)`, with `A = t^(-1/4)`.
    pub fn jones(&self, limits: KnotsLimits) -> Result<LaurentPolynomial<1>> {
        let bracket = self.kauffman_bracket(limits)?;
        let w = self.writhe();
        let mut jones = LaurentPolynomial::default();
        for ([a], coefficient) in bracket.terms {
            let degree = 3 * w - i64::from(a);
            assert_eq!(degree % 2, 0, "Jones exponents are half-integral");
            let half_degree = i32::try_from(degree / 2).map_err(|_| TopologyError::SizeOverflow)?;
            jones.add_term(
                [half_degree],
                if w % 2 == 0 {
                    coefficient
                } else {
                    -coefficient
                },
            );
        }
        Ok(jones)
    }

    /// Jones polynomial in the Khovanov convention `q = -A^(-2)`.
    /// This is `V(q²)` with the signed lift `t^(1/2) = -q` (irrelevant for knots).
    pub fn jones_in_khovanov_variable(&self, limits: KnotsLimits) -> Result<LaurentPolynomial<1>> {
        let mut jones = self.jones(limits)?;
        for ([degree], coefficient) in &mut jones.terms {
            if degree % 2 != 0 {
                *coefficient = -std::mem::take(coefficient);
            }
        }
        Ok(jones)
    }
}
