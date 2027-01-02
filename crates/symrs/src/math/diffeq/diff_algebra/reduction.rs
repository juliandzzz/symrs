use std::cmp::Ordering;

use symrs_algebra::Polynomial;

use super::polynomial::{coefficient, compact, degree, monomial, partial};
use super::{DiffAlgebraError, DiffAlgebraLimits, DifferentialRing, Jet, Result, Work};

/// Ritt–Kolchin differential pseudo-remainder. The remainder is fully reduced in the
/// divisor's leader and every proper derivative of it. A product of powers of the
/// initial and separant clears the reduction: the multiplied dividend differs from
/// the remainder by a polynomial combination of the divisor and its prolongations.
/// A nonzero polynomial in the coefficient ring is a unit for this operation.
pub fn d_prem(
    ring: &DifferentialRing,
    dividend: &Polynomial,
    divisor: &Polynomial,
    limits: DiffAlgebraLimits,
) -> Result<Polynomial> {
    if divisor.is_zero() {
        return Err(DiffAlgebraError::ZeroDivisor);
    }
    let mut work = Work::new(limits);
    ring.leader_entry(dividend, Some(&work))?;
    let Some(entry) = Entry::new(ring, compact(divisor.clone()), &work)? else {
        return Ok(Polynomial::zero());
    };
    reduce(ring, dividend, &[entry], &mut work)
}

pub(super) fn reduce(
    ring: &DifferentialRing,
    polynomial: &Polynomial,
    chain: &[Entry],
    work: &mut Work,
) -> Result<Polynomial> {
    let mut remainder = compact(polynomial.clone());
    while let Some(Reduction {
        index,
        reducer,
        shift,
        ..
    }) = reducible(ring, &remainder, chain)?
    {
        let symbol = remainder.variables()[index].clone();
        if shift.iter().all(|&n| n == 0) {
            remainder = pseudo_divide(
                remainder,
                &reducer.polynomial,
                &symbol,
                reducer.degree,
                &reducer.initial,
                work,
            )?;
        } else {
            let derived = ring.prolong(&reducer.polynomial, &shift, work)?;
            remainder = pseudo_divide(remainder, &derived, &symbol, 1, &reducer.separant, work)?;
        }
    }
    Ok(remainder)
}

/// Selects the greatest jet that can still be reduced. Every variable introduced by
/// a reduction (and every variable in its multiplier) ranks below that jet.
pub(super) fn reducible<'a>(
    ring: &DifferentialRing,
    polynomial: &Polynomial,
    chain: &'a [Entry],
) -> Result<Option<Reduction<'a>>> {
    let mut target: Option<Reduction<'a>> = None;
    for (index, symbol) in polynomial.variables().iter().enumerate() {
        let Some(jet) = ring.jet(symbol)? else {
            continue;
        };
        let exponent = degree(polynomial, index);
        if exponent == 0
            || target
                .as_ref()
                .is_some_and(|best| ring.compare(&jet, &best.jet).is_le())
        {
            continue;
        }
        for equation in chain {
            if let Some(shift) = equation.divides(&jet)
                && (exponent >= equation.degree || jet != equation.leader)
            {
                target = Some(Reduction {
                    jet,
                    index,
                    reducer: equation,
                    shift,
                });
                break;
            }
        }
    }
    Ok(target)
}

pub(super) struct Reduction<'a> {
    jet: Jet,
    index: usize,
    reducer: &'a Entry,
    shift: Vec<usize>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) struct Entry {
    pub(super) polynomial: Polynomial,
    pub(super) leader: Jet,
    pub(super) degree: u32,
    pub(super) initial: Polynomial,
    pub(super) separant: Polynomial,
    pub(super) multiplicative: Vec<bool>,
}

impl Entry {
    pub(super) fn divides(&self, target: &Jet) -> Option<Vec<usize>> {
        let shift = target.shift_from(&self.leader)?;
        shift
            .iter()
            .zip(&self.multiplicative)
            .all(|(&n, &allowed)| n == 0 || allowed)
            .then_some(shift)
    }

    pub(super) fn new(
        ring: &DifferentialRing,
        polynomial: Polynomial,
        work: &Work,
    ) -> Result<Option<Self>> {
        Ok(ring
            .leader_entry(&polynomial, Some(work))?
            .map(|(index, leader)| {
                let degree = degree(&polynomial, index);
                let initial = coefficient(&polynomial, index, degree);
                let separant = partial(&polynomial, index);
                Self {
                    polynomial,
                    leader,
                    degree,
                    initial,
                    separant,
                    multiplicative: Vec::new(),
                }
            }))
    }

    pub(super) fn compare(&self, other: &Self, ring: &DifferentialRing) -> Ordering {
        ring.compare(&self.leader, &other.leader)
            .then_with(|| self.degree.cmp(&other.degree))
    }
}

fn pseudo_divide(
    mut remainder: Polynomial,
    divisor: &Polynomial,
    symbol: &crate::Symbol,
    divisor_degree: u32,
    initial: &Polynomial,
    work: &mut Work,
) -> Result<Polynomial> {
    let dividend_degree = remainder
        .variables()
        .binary_search(symbol)
        .ok()
        .map_or(0, |index| degree(&remainder, index));
    let Some(mut power) = dividend_degree
        .checked_sub(divisor_degree)
        .map(|degree| degree + 1)
    else {
        return Ok(remainder);
    };
    while let Ok(index) = remainder.variables().binary_search(symbol) {
        let exponent = degree(&remainder, index);
        let Some(shift) = exponent.checked_sub(divisor_degree) else {
            break;
        };
        work.step()?;
        let leading_coefficient = coefficient(&remainder, index, exponent);
        let subtractor = leading_coefficient
            .mul(&monomial(symbol, shift))?
            .mul(divisor)?;
        remainder = compact(initial.mul(&remainder)? - subtractor);
        power -= 1;
        debug_assert!(
            !remainder
                .variables()
                .binary_search(symbol)
                .is_ok_and(|index| degree(&remainder, index) >= exponent)
        );
    }
    if remainder.is_zero() || power == 0 {
        return Ok(remainder);
    }
    // A degree drop can skip cancellation steps. Ordinary pseudo-division still
    // scales by the full initial power `degree(dividend) - degree(divisor) + 1`.
    let mut factor = initial.clone();
    while power != 0 {
        work.step()?;
        if !power.is_multiple_of(2) {
            remainder = remainder.mul(&factor)?;
        }
        power >>= 1;
        if power != 0 {
            factor = factor.mul(&factor)?;
        }
    }
    Ok(remainder)
}
