//! Dedekind witnesses and necessary conditions for an invariant block system.

use num_bigint::BigInt;
use num_integer::Integer;
use symrs_algebra::UniPolynomial;
use symrs_algebra::finite_field::{FiniteFieldError, FiniteFieldPolynomial, PrimeField};

use super::super::finite::{field_error, squarefree_factor_degrees};
use super::resolvent::PairResolvent;
use crate::Result;

pub(super) enum Action {
    ContainsAlternating { odd: bool },
    FivePairs(UniPolynomial),
    TwoBlocks,
    Unresolved,
}

pub(super) struct Frobenius {
    possible_factors: u16,
    block_sizes: Vec<usize>,
    inert_prime: Option<u64>,
    near_full_cycle: bool,
    transposition: bool,
    jordan_cycle: bool,
    odd: bool,
}

impl Frobenius {
    pub(super) fn search(integral: &[BigInt], max_prime: u32) -> Result<Self> {
        let n = integral.len() - 1;
        let mut evidence = Self {
            possible_factors: (1 << (n / 2 + 1)) - 2,
            block_sizes: (2..=n / 2).filter(|b| n.is_multiple_of(*b)).collect(),
            inert_prime: None,
            near_full_cycle: false,
            transposition: false,
            jordan_cycle: false,
            odd: false,
        };
        for prime in 2..=u64::from(max_prime) {
            symrs_core::check_cancelled()?;
            let field = match PrimeField::new(prime) {
                Ok(field) => field,
                Err(FiniteFieldError::InvalidModulus { .. }) => continue,
                Err(error) => return Err(field_error(error)),
            };
            let reduced = FiniteFieldPolynomial::from_integer_coefficients(field, integral)
                .map_err(field_error)?;
            if reduced.degree() != Some(n) {
                continue;
            }
            let Some(cycles) = squarefree_factor_degrees(reduced)? else {
                continue;
            };
            evidence.observe(n, prime, &cycles);
            // Small primes can supply an odd permutation much more cheaply
            // than forming the exact discriminant after the Jordan test.
            if evidence.proves_irreducible()
                && evidence.forces_alternating()
                && (evidence.odd || prime >= n as u64)
            {
                break;
            }
        }
        Ok(evidence)
    }

    pub(super) fn proves_irreducible(&self) -> bool {
        self.possible_factors == 0
    }

    // Conditional on transitivity, established separately over Q when needed.
    pub(super) fn forces_alternating(&self) -> bool {
        self.jordan_cycle && self.block_sizes.is_empty()
    }

    pub(super) fn transitive_action(mut self, integral: &[BigInt]) -> Result<Action> {
        let n = integral.len() - 1;
        // On five pairs the fifth power of a 10-cycle flips all pairs,
        // and the fourth power of an 8-cycle flips all but one.
        let full_flips = n == 10 && self.inert_prime.is_some() && self.near_full_cycle;
        if !self.jordan_cycle && !full_flips {
            return Ok(Action::Unresolved);
        }
        if !self.block_sizes.is_empty() {
            let pairs = PairResolvent::factor(integral, self.inert_prime)?;
            self.block_sizes.retain(|&b| pairs.permits_blocks(n, b));
            if n == 10
                && self.near_full_cycle
                && (self.transposition || full_flips)
                && let Some(quotient) = pairs.matching
            {
                // The simple factor proves the matching. Conjugates of a
                // single flip now give every independent flip.
                return Ok(Action::FivePairs(quotient));
            }
            // A surviving size requires a proper pair-resolvent factor, impossible
            // for S_n (all sums are distinct and conjugate). So the graph of
            // conjugate transpositions is disconnected. Its components are blocks
            // and their edges generate the full symmetric group in each component.
            if self.transposition && matches!(self.block_sizes.as_slice(), [b] if 2 * b == n) {
                return Ok(Action::TwoBlocks);
            }
        }
        Ok(if self.forces_alternating() {
            Action::ContainsAlternating { odd: self.odd }
        } else {
            Action::Unresolved
        })
    }

    fn observe(&mut self, n: usize, prime: u64, cycles: &[usize]) {
        // Each rational factor survives every full-degree reduction, so its
        // degree must be a subset sum in *each* modular factorization.
        self.possible_factors &= cycles.iter().fold(1_u16, |s, degree| s | (s << degree));
        self.odd |= (n - cycles.len()) % 2 == 1;
        if cycles.len() == 1 {
            self.inert_prime.get_or_insert(prime);
        }
        self.near_full_cycle |= cycles.contains(&(n - 2));
        self.block_sizes
            .retain(|&b| permits_blocks(cycles, b, (1 << cycles.len()) - 1));
        self.transposition |= isolates(cycles, 2);
        // Jordan: a primitive group with a prime p-cycle, p <= n-3,
        // contains A_n. For n = 5 a 3-cycle also forces A5 or S5.
        self.jordan_cycle |= self.transposition
            || [3, 5, 7]
                .into_iter()
                .any(|p| (p <= n - 3 || (n == 5 && p == 3)) && isolates(cycles, p));
    }
}

fn isolates(cycles: &[usize], prime: usize) -> bool {
    // Raising to the lcm of all the other lengths preserves this p-cycle.
    cycles
        .iter()
        .copied()
        .filter(|length| length % prime == 0)
        .eq([prime])
}

// A cycle of r blocks of size b contains root cycles of total length rb,
// each divisible by r. Partition the cycles into such bundles, choosing the
// bundle of the first remaining cycle to avoid reordering identical blocks.
fn permits_blocks(cycles: &[usize], b: usize, remaining: u16) -> bool {
    if remaining == 0 {
        return true;
    }
    let first = remaining.isolate_lowest_one();
    let mut bundle = remaining;
    while bundle != 0 {
        if bundle & first != 0 {
            let (mut total, mut divisor) = (0_usize, 0_usize);
            for (i, &length) in cycles.iter().enumerate() {
                if bundle & (1 << i) != 0 {
                    total += length;
                    divisor = divisor.gcd(&length);
                }
            }
            if total.is_multiple_of(b)
                && divisor.is_multiple_of(total / b)
                && permits_blocks(cycles, b, remaining ^ bundle)
            {
                return true;
            }
        }
        bundle = (bundle - 1) & remaining;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cycles_may_rotate_whole_blocks_or_stay_inside_them() {
        let permits = |cycles: &[usize], b| permits_blocks(cycles, b, (1 << cycles.len()) - 1);
        assert!(permits(&[2, 4], 3)); // both blocks rotate
        assert!(permits(&[2, 4], 2)); // one fixed pair and two rotating pairs
        assert!(permits(&[1, 1, 4], 2));
        assert!(!permits(&[1, 1, 4], 3));
        assert!(permits(&[1, 2, 3], 3));
        assert!(!permits(&[1, 2, 3], 2));
    }

    #[test]
    fn a_prime_divisor_of_the_order_is_not_a_prime_cycle() {
        assert!(!isolates(&[2, 4], 2));
        assert!(!isolates(&[3, 3], 3));
        assert!(!isolates(&[6], 3));
        assert!(isolates(&[2, 3, 7], 7));
    }
}
