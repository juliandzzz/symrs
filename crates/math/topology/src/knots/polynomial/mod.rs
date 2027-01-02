//! Exact Laurent polynomials and the Kauffman state sum.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_traits::One;
use symrs_algebra::polynomial::SparseLaurent;

use crate::{Result, TopologyError};

use super::{KnotsLimits, LinkDiagram, check_limit};

/// A sparse Laurent polynomial over the integers with fixed variable order.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct LaurentPolynomial<const N: usize> {
    terms: SparseLaurent<[i32; N], BigInt>,
}

impl<const N: usize> LaurentPolynomial<N> {
    /// Nonzero coefficients indexed by their exponent vectors.
    pub fn terms(&self) -> &BTreeMap<[i32; N], BigInt> {
        self.terms.as_map()
    }

    pub(super) fn add_term(&mut self, exponents: [i32; N], coefficient: BigInt) {
        self.terms.add_term(exponents, coefficient);
    }
}

impl LinkDiagram {
    /// Computes the Kauffman bracket in `A`, with `<unknot> = 1`.
    pub fn kauffman_bracket(&self, limits: KnotsLimits) -> Result<LaurentPolynomial<1>> {
        let states = self.checked_cube_size(limits)?;
        let mut sum = KauffmanSum::default();
        for state in 0..states {
            symrs_core::check_cancelled()?;
            sum.record(self.crossing_count(), state, self.resolve(state)?.circles());
        }
        sum.bracket(limits)
    }

    /// Writhe-normalized Jones polynomial in `t^(1/2)`, with `A = t^(-1/4)`.
    pub fn jones(&self, limits: KnotsLimits) -> Result<LaurentPolynomial<1>> {
        self.kauffman_bracket(limits)?
            .normalize_writhe(self.writhe())
    }

    /// Jones polynomial in the Khovanov convention `q = -A^(-2)`.
    /// This is `V(q²)` with the signed lift `t^(1/2) = -q` (irrelevant for knots).
    pub fn jones_in_khovanov_variable(&self, limits: KnotsLimits) -> Result<LaurentPolynomial<1>> {
        Ok(self.jones(limits)?.in_khovanov_variable())
    }
}

/// Bracket multiplicities, accumulated during either traversal of the cube.
#[derive(Default)]
pub(super) struct KauffmanSum {
    multiplicities: BTreeMap<(i32, usize), usize>,
}

impl KauffmanSum {
    pub(super) fn record(&mut self, crossings: usize, state: usize, circles: usize) {
        // Both the crossing count and the number of states fit a machine word.
        let a = crossings as i32 - 2 * state.count_ones() as i32;
        *self.multiplicities.entry((a, circles - 1)).or_default() += 1;
    }

    pub(super) fn bracket(self, limits: KnotsLimits) -> Result<LaurentPolynomial<1>> {
        let mut bracket = LaurentPolynomial::default();
        for ((a, circles), count) in self.multiplicities {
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
                symrs_core::check_cancelled()?;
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
}

impl LaurentPolynomial<1> {
    pub(super) fn normalize_writhe(self, w: i64) -> Result<Self> {
        let mut jones = LaurentPolynomial::default();
        for ([a], coefficient) in self.terms {
            symrs_core::check_cancelled()?;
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

    pub(super) fn in_khovanov_variable(self) -> Self {
        let terms = self
            .terms
            .into_iter()
            .map(|([degree], coefficient)| {
                (
                    [degree],
                    if degree % 2 == 0 {
                        coefficient
                    } else {
                        -coefficient
                    },
                )
            })
            .collect();
        Self { terms }
    }
}
