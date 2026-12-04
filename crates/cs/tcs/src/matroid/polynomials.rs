//! Exact polynomial invariants of a matroid rank table.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::{Monomial, Polynomial, UniPolynomial};
use symrs_core::Symbol;

use super::{Matroid, cardinality};
use crate::{Result, TcsError, TcsLimits};

impl Matroid {
    /// Computes `T_M(x, y)` in the ordered ambient ring `Q[x, y]`.
    pub fn tutte_polynomial(&self, limits: TcsLimits) -> Result<Polynomial> {
        let rank = self.full_rank();
        let x_width = rank + 1;
        let y_width = self.ground.len() - rank + 1;
        let cells = x_width * y_width;
        let states = self.ranks.len();
        limits.require_states(states)?;
        limits.require_matrix(x_width, y_width)?;
        let shift_work = cells * (x_width + y_width - 2) / 2;
        let work = states
            .checked_add(shift_work + 2 * cells)
            .ok_or(TcsError::LimitExceeded("matroid Tutte polynomial work"))?;
        limits.require_work(work)?;

        let mut counts = vec![0_usize; cells];
        for mask in 0..states {
            let subset_rank = self.rank_of(mask);
            let corank = rank - subset_rank;
            let nullity = cardinality(mask) - subset_rank;
            counts[corank * y_width + nullity] += 1;
        }
        let mut coefficients: Vec<_> = counts.into_iter().map(BigInt::from).collect();
        shift_by_minus_one(&mut coefficients, y_width);
        for row in coefficients.chunks_exact_mut(y_width) {
            shift_by_minus_one(row, 1);
        }
        let terms = coefficients
            .into_iter()
            .enumerate()
            .filter(|(_, coefficient)| !coefficient.is_zero())
            .map(|(index, coefficient)| {
                let exponents = [(index / y_width) as u32, (index % y_width) as u32];
                (
                    Monomial(Box::new(exponents)),
                    BigRational::from_integer(coefficient),
                )
            })
            .collect();
        Ok(Polynomial {
            variables: vec![Symbol::new("x"), Symbol::new("y")],
            terms,
        })
    }

    /// Computes `χ_M(t) = Σ_{A⊆E} (−1)^|A| t^(r(E)−r(A))`.
    pub fn characteristic_polynomial(&self, limits: TcsLimits) -> Result<UniPolynomial> {
        let rank = self.full_rank();
        let states = self.ranks.len();
        limits.require_states(states)?;
        let work = states.checked_add(rank + 1).ok_or(TcsError::LimitExceeded(
            "matroid characteristic polynomial work",
        ))?;
        limits.require_work(work)?;
        let mut coefficients = vec![BigInt::zero(); rank + 1];
        for mask in 0..states {
            let sign = if cardinality(mask).is_multiple_of(2) {
                1
            } else {
                -1
            };
            coefficients[rank - self.rank_of(mask)] += sign;
        }
        Ok(UniPolynomial::from_coefficients(
            coefficients.into_iter().map(BigRational::from_integer),
        ))
    }
}

fn shift_by_minus_one(coefficients: &mut [BigInt], stride: usize) {
    // Horner substitution along one exponent axis; `stride` groups parallel coefficients.
    let degree = coefficients.len() / stride - 1;
    for start in (0..degree).rev() {
        for term in start..degree {
            let (lower, upper) = coefficients.split_at_mut((term + 1) * stride);
            for (coefficient, next) in lower[term * stride..].iter_mut().zip(&upper[..stride]) {
                *coefficient -= next;
            }
        }
    }
}
