use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::{Monomial, Polynomial};
use symrs_core::Symbol;

use crate::{TcsError, TcsLimits};

pub(super) struct AlgebraWork {
    limits: TcsLimits,
    spent: usize,
}

impl AlgebraWork {
    pub(super) fn new(limits: TcsLimits) -> Self {
        Self { limits, spent: 0 }
    }

    pub(super) fn charge(&mut self, factors: &[usize]) -> Result<(), TcsError> {
        let work = if factors.contains(&0) {
            0
        } else {
            factors
                .iter()
                .try_fold(1usize, |work, &n| work.checked_mul(n).ok_or(SIZE_OVERFLOW))?
        };
        self.spent = self.spent.checked_add(work).ok_or(SIZE_OVERFLOW)?;
        self.limits.require_work(self.spent)
    }

    pub(super) fn states(&self, count: usize) -> Result<(), TcsError> {
        self.limits.require_states(count)
    }

    pub(super) fn matrix(&self, rows: usize, cols: usize) -> Result<(), TcsError> {
        self.limits.require_matrix(rows, cols)
    }

    pub(super) fn ring(&mut self, variables: &[Symbol]) -> Result<(), TcsError> {
        self.states(variables.len())?;
        self.charge(&[variables.len()])?;
        if !variables.is_sorted() || variables.windows(2).any(|p| p[0] == p[1]) {
            return Err(TcsError::InvalidInput(
                "ring variables must be sorted and distinct",
            ));
        }
        Ok(())
    }

    pub(super) fn polynomial(
        &mut self,
        polynomial: &Polynomial,
        ring: Option<&[Symbol]>,
    ) -> Result<(), TcsError> {
        let variables = polynomial.variables();
        self.ring(variables)?;
        if let Some(ring) = ring {
            self.charge(&[variables.len(), search_cost(ring.len())])?;
            if variables.iter().any(|v| ring.binary_search(v).is_err()) {
                return Err(TcsError::InvalidInput(
                    "polynomial uses an undeclared variable",
                ));
            }
        }
        self.states(polynomial.term_count())?;
        self.charge(&[polynomial.term_count(), variables.len().max(1)])?;
        for (powers, coefficient) in polynomial {
            if powers.len() != variables.len() || coefficient.is_zero() {
                return Err(TcsError::InvalidInput("noncanonical polynomial term"));
            }
            rational(coefficient)?;
        }
        Ok(())
    }

    pub(super) fn add(
        &mut self,
        left: &Polynomial,
        right: &Polynomial,
    ) -> Result<Polynomial, TcsError> {
        self.check_sum(left, right)?;
        Ok(left + right)
    }

    pub(super) fn equal(
        &mut self,
        left: &Polynomial,
        right: &Polynomial,
    ) -> Result<bool, TcsError> {
        self.check_sum(left, right)?;
        Ok((left - right).is_zero())
    }

    fn check_sum(&mut self, left: &Polynomial, right: &Polynomial) -> Result<(), TcsError> {
        let terms = sum_size(left.term_count(), right.term_count())?;
        let width = sum_size(left.variables().len(), right.variables().len())?;
        self.states(terms)?;
        self.charge(&[terms.max(1), width.max(1)])
    }

    pub(super) fn multiply(
        &mut self,
        left: &Polynomial,
        right: &Polynomial,
    ) -> Result<Polynomial, TcsError> {
        if left.is_zero() || right.is_zero() {
            return Ok(Polynomial::zero());
        }
        let pairs = left
            .term_count()
            .checked_mul(right.term_count())
            .ok_or(SIZE_OVERFLOW)?;
        let width = sum_size(left.variables().len(), right.variables().len())?;
        self.states(pairs)?;
        self.charge(&[pairs, width.max(1)])?;
        left.mul(right)
            .map_err(|_| TcsError::LimitExceeded("polynomial exponent exceeds u32"))
    }

    pub(super) fn scale(
        &mut self,
        polynomial: &Polynomial,
        scalar: &BigRational,
    ) -> Result<Polynomial, TcsError> {
        self.charge(&[
            polynomial.term_count().max(1),
            polynomial.variables().len().max(1),
        ])?;
        if scalar.is_zero() {
            return Ok(Polynomial::zero());
        }
        let mut result = polynomial.clone();
        for coefficient in result.terms.values_mut() {
            *coefficient *= scalar;
        }
        Ok(result)
    }
}

pub(super) const SIZE_OVERFLOW: TcsError =
    TcsError::LimitExceeded("proof complexity size overflow");

pub(super) fn sum_size(a: usize, b: usize) -> Result<usize, TcsError> {
    a.checked_add(b).ok_or(SIZE_OVERFLOW)
}

pub(super) fn search_cost(size: usize) -> usize {
    (usize::BITS - size.leading_zeros()).max(1) as usize
}

pub(super) fn rational(value: &BigRational) -> Result<(), TcsError> {
    if !value.denom().is_positive() || !value.numer().gcd(value.denom()).is_one() {
        return Err(TcsError::InvalidInput("noncanonical rational coefficient"));
    }
    Ok(())
}

pub(super) fn degree(powers: &[u32]) -> Result<u64, TcsError> {
    powers.iter().try_fold(0u64, |sum, &exp| {
        sum.checked_add(u64::from(exp)).ok_or(SIZE_OVERFLOW)
    })
}

pub(super) fn polynomial_degree(poly: &Polynomial) -> Result<u64, TcsError> {
    poly.terms()
        .try_fold(0, |max, (powers, _)| Ok(max.max(degree(powers)?)))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum MonomialKind {
    Ordinary,
    Squarefree,
}

impl MonomialKind {
    pub(super) fn product_power(self, left: u32, right: u32) -> Result<u32, TcsError> {
        match self {
            Self::Ordinary => left.checked_add(right).ok_or(SIZE_OVERFLOW),
            Self::Squarefree => Ok(left.max(right)),
        }
    }
}

pub(super) fn monomial_count(
    kind: MonomialKind,
    arity: usize,
    degree: u32,
    work: &mut AlgebraWork,
) -> Result<usize, TcsError> {
    let degree = usize::try_from(degree).map_err(|_| SIZE_OVERFLOW)?;
    work.states(1)?;
    let (n, k) = match kind {
        MonomialKind::Ordinary => (sum_size(arity, degree)?, arity.min(degree)),
        MonomialKind::Squarefree => (arity, arity.min(degree)),
    };
    let mut term = 1usize;
    let mut count = 1usize;
    for i in 1..=k {
        work.charge(&[1])?;
        let next = (term as u128 * (n - i + 1) as u128) / i as u128;
        term = usize::try_from(next).map_err(|_| SIZE_OVERFLOW)?;
        count = match kind {
            MonomialKind::Ordinary => term,
            MonomialKind::Squarefree => sum_size(count, term)?,
        };
        work.states(count)?;
    }
    Ok(count)
}

pub(super) fn monomial_basis(
    kind: MonomialKind,
    arity: usize,
    degree: u32,
    count: usize,
    work: &mut AlgebraWork,
) -> Result<Vec<Monomial>, TcsError> {
    work.charge(&[count, arity.max(1)])?;
    let mut basis = Vec::new();
    basis.try_reserve_exact(count).map_err(|_| SIZE_OVERFLOW)?;
    let mut powers = vec![0; arity];
    let mut total = 0;
    for _ in 0..count {
        basis.push(Monomial(powers.clone().into_boxed_slice()));
        for power in powers.iter_mut().rev() {
            if total < degree && (kind == MonomialKind::Ordinary || *power == 0) {
                *power += 1;
                total += 1;
                break;
            }
            total -= *power;
            *power = 0;
        }
    }
    Ok(basis)
}

pub(super) fn multilinearize(
    polynomial: &Polynomial,
    work: &mut AlgebraWork,
) -> Result<Polynomial, TcsError> {
    use std::collections::BTreeMap;

    work.charge(&[polynomial.term_count(), polynomial.variables().len().max(1)])?;
    let mut terms = BTreeMap::<Monomial, BigRational>::new();
    for (powers, coefficient) in polynomial {
        let powers = powers.iter().map(|&power| u32::from(power != 0)).collect();
        *terms.entry(Monomial(powers)).or_default() += coefficient;
    }
    terms.retain(|_, coefficient| !coefficient.is_zero());
    Ok(Polynomial {
        variables: polynomial.variables().to_vec(),
        terms,
    })
}

pub(super) fn positions(poly: &Polynomial, ring: &[Symbol]) -> Vec<usize> {
    poly.variables()
        .iter()
        .map(|v| {
            ring.binary_search(v)
                .expect("polynomial was checked against the declared ring")
        })
        .collect()
}

pub(super) fn ideal_combination(
    ring: Option<&[Symbol]>,
    generators: &[Polynomial],
    cofactors: &[Polynomial],
    max_degree: u32,
    work: &mut AlgebraWork,
) -> Result<Option<Polynomial>, TcsError> {
    if generators.len() != cofactors.len() {
        return Err(TcsError::InvalidInput(
            "one cofactor is required per equality",
        ));
    }
    work.states(generators.len())?;
    work.charge(&[generators.len()])?;
    let mut sum = Polynomial::zero();
    for (generator, cofactor) in generators.iter().zip(cofactors) {
        work.polynomial(generator, ring)?;
        work.polynomial(cofactor, ring)?;
        if generator.is_zero() || cofactor.is_zero() {
            continue;
        }
        let product_degree = polynomial_degree(generator)?
            .checked_add(polynomial_degree(cofactor)?)
            .ok_or(SIZE_OVERFLOW)?;
        if product_degree > u64::from(max_degree) {
            return Ok(None);
        }
        let product = work.multiply(generator, cofactor)?;
        sum = work.add(&sum, &product)?;
    }
    Ok(Some(sum))
}

pub(super) fn zero_matrix(
    rows: usize,
    cols: usize,
    work: &mut AlgebraWork,
) -> Result<Vec<Vec<BigRational>>, TcsError> {
    work.matrix(rows, cols)?;
    work.charge(&[rows, cols.max(1)])?;
    let mut matrix = Vec::new();
    matrix.try_reserve_exact(rows).map_err(|_| SIZE_OVERFLOW)?;
    if rows > 0 {
        let mut row = Vec::new();
        row.try_reserve_exact(cols).map_err(|_| SIZE_OVERFLOW)?;
        row.resize(cols, BigRational::zero());
        matrix.resize(rows, row);
    }
    Ok(matrix)
}
