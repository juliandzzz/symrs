//! Exact rational moment and polynomial certificates for sum-of-squares reasoning.

mod ldl;
mod moments;

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs_algebra::Polynomial;

use crate::{TcsError, TcsLimits};

use super::algebra::{
    AlgebraWork, SIZE_OVERFLOW, ideal_combination, multilinearize, polynomial_degree, rational,
};

pub use ldl::{LdlCertificate, certify_psd};
pub use moments::{MomentMatrix, Pseudoexpectation, PseudoexpectationCertificate};

/// Equations `h = 0` and weak inequalities `g >= 0` over the reals.
#[derive(Clone, Copy, Debug)]
pub struct SosConstraints<'a> {
    pub equalities: &'a [Polynomial],
    pub inequalities: &'a [Polynomial],
}

/// One term `weight * polynomial^2` with a nonnegative rational weight.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct WeightedSquare {
    pub weight: BigRational,
    pub polynomial: Polynomial,
}

/// A sum of weighted squares times a product of distinct inequality generators.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SosPreorderTerm {
    /// Increasing, zero-based indices. An empty list denotes the product `1`.
    pub inequalities: Vec<usize>,
    pub squares: Vec<WeightedSquare>,
}

/// A rational ideal-plus-preorder identity, with explicit squares and cofactors.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PositivstellensatzCertificate {
    /// One cofactor per equation, in the same order as the equations.
    pub equality_cofactors: Vec<Polynomial>,
    pub terms: Vec<SosPreorderTerm>,
}

impl PositivstellensatzCertificate {
    /// Checks that `target` equals the indicated equality combination plus
    /// the preorder terms, which proves `target >= 0` on the feasible set.
    /// Pass `-1` as the target to verify a refutation. Each nonzero summand
    /// (one equality multiple or one weighted square times its generators)
    /// must have total degree at most `max_degree`.
    ///
    /// # Errors
    /// Returns an error for malformed input, invalid indices or exhausted resources.
    pub fn verify(
        &self,
        target: &Polynomial,
        constraints: SosConstraints<'_>,
        max_degree: u32,
        limits: TcsLimits,
    ) -> Result<bool, TcsError> {
        self.verify_identity(
            IdentityTarget::Polynomial(target),
            constraints,
            max_degree,
            limits,
        )
    }

    /// Checks the identity `-1` modulo all `x_i^2 - x_i` and requires every
    /// listed square weight to be strictly positive. The degree bound is on
    /// each formal summand before reduction.
    ///
    /// # Errors
    /// Returns an error for malformed input, invalid indices or exhausted resources.
    pub fn verify_boolean_refutation(
        &self,
        constraints: SosConstraints<'_>,
        max_degree: u32,
        limits: TcsLimits,
    ) -> Result<bool, TcsError> {
        self.verify_identity(
            IdentityTarget::BooleanContradiction,
            constraints,
            max_degree,
            limits,
        )
    }

    fn verify_identity(
        &self,
        target: IdentityTarget<'_>,
        constraints: SosConstraints<'_>,
        max_degree: u32,
        limits: TcsLimits,
    ) -> Result<bool, TcsError> {
        let mut work = AlgebraWork::new(limits);
        if let IdentityTarget::Polynomial(target) = target {
            work.polynomial(target, None)?;
        }
        let strict_weights = matches!(target, IdentityTarget::BooleanContradiction);
        work.states(self.terms.len())?;
        work.states(constraints.inequalities.len())?;
        work.charge(&[self.terms.len()])?;
        work.charge(&[constraints.inequalities.len()])?;
        for inequality in constraints.inequalities {
            work.polynomial(inequality, None)?;
        }
        let Some(mut sum) = ideal_combination(
            None,
            constraints.equalities,
            &self.equality_cofactors,
            max_degree,
            &mut work,
        )?
        else {
            return Ok(false);
        };
        for term in &self.terms {
            let Some(expanded) = expand_term(
                term,
                constraints.inequalities,
                max_degree,
                strict_weights,
                &mut work,
            )?
            else {
                return Ok(false);
            };
            sum = work.add(&sum, &expanded)?;
        }
        match target {
            IdentityTarget::Polynomial(target) => work.equal(&sum, target),
            IdentityTarget::BooleanContradiction => {
                let reduced = multilinearize(&sum, &mut work)?;
                work.equal(&reduced, &-Polynomial::one())
            }
        }
    }
}

enum IdentityTarget<'a> {
    Polynomial(&'a Polynomial),
    BooleanContradiction,
}

fn expand_term(
    term: &SosPreorderTerm,
    inequalities: &[Polynomial],
    max_degree: u32,
    strict_weights: bool,
    work: &mut AlgebraWork,
) -> Result<Option<Polynomial>, TcsError> {
    work.states(term.inequalities.len())?;
    work.states(term.squares.len())?;
    work.charge(&[term.inequalities.len()])?;
    work.charge(&[term.squares.len()])?;
    if term.inequalities.windows(2).any(|p| p[0] >= p[1])
        || term
            .inequalities
            .last()
            .is_some_and(|&index| index >= inequalities.len())
    {
        return Err(TcsError::InvalidInput(
            "invalid preorder inequality indices",
        ));
    }
    let factors = || term.inequalities.iter().map(|&index| &inequalities[index]);
    let zero_factor = factors().any(Polynomial::is_zero);
    let mut factor_degree = 0u64;
    if !zero_factor {
        for factor in factors() {
            work.charge(&[factor.term_count(), factor.variables().len().max(1)])?;
            factor_degree = factor_degree
                .checked_add(polynomial_degree(factor)?)
                .ok_or(SIZE_OVERFLOW)?;
        }
    }

    let mut sum_of_squares = Polynomial::zero();
    for square in &term.squares {
        rational(&square.weight)?;
        work.polynomial(&square.polynomial, None)?;
        if square.weight.is_negative() || (strict_weights && square.weight.is_zero()) {
            return Ok(None);
        }
        if zero_factor || square.weight.is_zero() || square.polynomial.is_zero() {
            continue;
        }
        let square_degree = polynomial_degree(&square.polynomial)?
            .checked_mul(2)
            .ok_or(SIZE_OVERFLOW)?;
        if factor_degree
            .checked_add(square_degree)
            .ok_or(SIZE_OVERFLOW)?
            > u64::from(max_degree)
        {
            return Ok(None);
        }
        let squared = work.multiply(&square.polynomial, &square.polynomial)?;
        let weighted = work.scale(&squared, &square.weight)?;
        sum_of_squares = work.add(&sum_of_squares, &weighted)?;
    }
    if !sum_of_squares.is_zero() {
        for factor in factors() {
            sum_of_squares = work.multiply(&sum_of_squares, factor)?;
        }
    }
    Ok(Some(sum_of_squares))
}
