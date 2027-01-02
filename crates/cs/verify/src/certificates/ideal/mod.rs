//! Exact indexed cofactor certificates in Q[x₀, …, xₙ₋₁].

mod groebner;
mod json;
mod lean;

use symrs::{Polynomial, Symbol};
use symrs_core::check_cancelled;

use super::{CertificateError, Result, SparsePolynomial, SparseTerm, sparse::variable_slots};
use crate::polynomial::{PolynomialLimits, Work};
use CertificateError::InvalidWitness;

/// Term order in the **supplied** variable sequence, first variable greatest.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Order {
    Lex,
    Grevlex,
}

/// Every row indexes the shared `cofactors` table once per generator, in order.
/// Indices start at zero. Each table entry must be used at least once.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum IdealWitness {
    /// `target = ∑ cofactors[row[i]] * generators[i]`.
    Membership {
        generators: Vec<SparsePolynomial>,
        target: SparsePolynomial,
        cofactors: Vec<SparsePolynomial>,
        row: Vec<usize>,
    },
    /// Membership of `target ^ power`, with strictly positive `power`.
    Radical {
        generators: Vec<SparsePolynomial>,
        target: SparsePolynomial,
        power: u32,
        cofactors: Vec<SparsePolynomial>,
        row: Vec<usize>,
    },
    /// Membership of one, refuting simultaneous vanishing.
    Nullstellensatz {
        generators: Vec<SparsePolynomial>,
        cofactors: Vec<SparsePolynomial>,
        row: Vec<usize>,
    },
    /// One row per generator for each of the two inclusions.
    Equality {
        left: Vec<SparsePolynomial>,
        right: Vec<SparsePolynomial>,
        cofactors: Vec<SparsePolynomial>,
        left_in_right: Vec<Vec<usize>>,
        right_in_left: Vec<Vec<usize>>,
    },
    /// Gröbner basis of its own ideal. Rows in lexicographic `(i,j)` order
    /// for all `i < j` represent `(L/LTᵢ)gᵢ − (L/LTⱼ)gⱼ` strictly below
    /// `L = lcm(LMᵢ, LMⱼ)`. Use `Equality` to certify another generating set.
    Groebner {
        basis: Vec<SparsePolynomial>,
        order: Order,
        cofactors: Vec<SparsePolynomial>,
        pairs: Vec<Vec<usize>>,
    },
}

impl IdealWitness {
    /// Reconstructs every identity over the rationals without running ideal search.
    ///
    /// # Errors
    /// Returns an error for malformed data, failed obligations, cancellation or arithmetic overflow.
    pub fn verify(&self, variables: &[Symbol]) -> Result<()> {
        check_cancelled()?;
        variable_slots(variables)?;
        let cofactors = self.cofactors();
        let mut replay = Replay {
            work: Work::new(PolynomialLimits::unbounded()),
            pool: expand(cofactors, variables)?,
            used: vec![false; cofactors.len()],
        };
        match self {
            Self::Membership {
                generators,
                target,
                row,
                ..
            } => {
                replay.row(
                    &expand(generators, variables)?,
                    row,
                    &target.to_polynomial(variables)?,
                )?;
            }
            Self::Radical {
                generators,
                target,
                power,
                row,
                ..
            } => {
                if *power == 0 {
                    return Err(InvalidWitness("radical power must be positive"));
                }
                let target = target.to_polynomial(variables)?;
                let powered = replay.work.pow(&target, *power)?;
                replay.row(&expand(generators, variables)?, row, &powered)?;
            }
            Self::Nullstellensatz {
                generators, row, ..
            } => {
                replay.row(&expand(generators, variables)?, row, &Polynomial::one())?;
            }
            Self::Equality {
                left,
                right,
                left_in_right,
                right_in_left,
                ..
            } => {
                let left = expand(left, variables)?;
                let right = expand(right, variables)?;
                replay.inclusion(&left, &right, left_in_right)?;
                replay.inclusion(&right, &left, right_in_left)?;
            }
            Self::Groebner {
                basis,
                order,
                pairs,
                ..
            } => {
                replay.buchberger(variables, basis, *order, cofactors, pairs)?;
            }
        }
        if replay.used.contains(&false) {
            return Err(InvalidWitness("unused cofactor"));
        }
        Ok(())
    }

    fn cofactors(&self) -> &[SparsePolynomial] {
        match self {
            Self::Membership { cofactors, .. }
            | Self::Radical { cofactors, .. }
            | Self::Nullstellensatz { cofactors, .. }
            | Self::Equality { cofactors, .. }
            | Self::Groebner { cofactors, .. } => cofactors,
        }
    }
}

fn powers(term: &SparseTerm, width: usize) -> Vec<u32> {
    let mut powers = vec![0; width];
    for &(i, e) in &term.e {
        powers[i] = e;
    }
    powers
}

fn expand(polys: &[SparsePolynomial], variables: &[Symbol]) -> Result<Vec<Polynomial>> {
    polys
        .iter()
        .map(|p| {
            check_cancelled()?;
            p.to_polynomial(variables)
        })
        .collect()
}

struct Replay {
    work: Work,
    pool: Vec<Polynomial>,
    used: Vec<bool>,
}

impl Replay {
    fn inclusion(
        &mut self,
        targets: &[Polynomial],
        generators: &[Polynomial],
        rows: &[Vec<usize>],
    ) -> Result<()> {
        if rows.len() != targets.len() {
            return Err(InvalidWitness("expected one row per inclusion target"));
        }
        for (target, row) in targets.iter().zip(rows) {
            self.row(generators, row, target)?;
        }
        Ok(())
    }

    fn row(&mut self, generators: &[Polynomial], row: &[usize], target: &Polynomial) -> Result<()> {
        if generators.len() != row.len() {
            return Err(InvalidWitness("expected one cofactor index per generator"));
        }
        let mut sum = Polynomial::zero();
        for (generator, &index) in generators.iter().zip(row) {
            check_cancelled()?;
            let cofactor = self
                .pool
                .get(index)
                .ok_or(InvalidWitness("invalid cofactor index"))?;
            self.used[index] = true;
            if cofactor.is_zero() || generator.is_zero() {
                continue;
            }
            let term = self.work.mul(generator, cofactor)?;
            sum = self.work.add(&sum, &term)?;
        }
        if !self.work.sub(&sum, target)?.is_zero() {
            return Err(CertificateError::IdentityMismatch);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
