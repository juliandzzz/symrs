use std::{borrow::Cow, cmp::Ordering};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::math::solving::real_algebraic::{RealAlgebraic, real_roots_with_limits};
use crate::{Polynomial, Symbol};

use super::algebraic::{exact_rational, fiber_eliminant, sign_at, vanishes_after_specialization};
use super::limits::{GeometryError, GeometryResource, Work, exceeded};
use super::polynomials::{coefficients, degree, derivative};

/// Sorted union of the Lazard evaluations’ real roots. A norm root is
/// accepted only if it vanishes on the selected fiber.
pub(super) fn stack_roots(
    polynomials: &[Polynomial],
    variable: &Symbol,
    sample: &[(Symbol, RealAlgebraic)],
    work: &mut Work,
) -> Result<Vec<RealAlgebraic>, GeometryError> {
    let mut roots = Vec::new();
    for polynomial in polynomials {
        let polynomial = match specialized_degree(polynomial, variable, sample, work)? {
            Some(0) => continue,
            Some(_) => Cow::Borrowed(polynomial),
            None => {
                work.note_nullification();
                let jet = valuation_jet(polynomial, sample, work)?;
                match specialized_degree(&jet, variable, sample, work)? {
                    Some(0) => continue,
                    Some(_) => Cow::Owned(jet),
                    None => return Err(GeometryError::Invariant("zero Lazard evaluation")),
                }
            }
        };
        let eliminant = fiber_eliminant(&polynomial, sample, work)?;
        if degree(&eliminant, variable) == 0 {
            return Err(GeometryError::Invariant(
                "positive-degree fiber has a constant eliminant",
            ));
        }
        work.step(degree(&eliminant, variable) as usize)?;
        let mut complete = sample.to_vec();
        for mut candidate in real_roots_with_limits(&eliminant, work.algebraic())? {
            if let Some(value) = exact_rational(&candidate, work)? {
                candidate = RealAlgebraic::from_rational_with_limits(value, work.algebraic())?;
            }
            complete.push((variable.clone(), candidate.clone()));
            let accepted = sign_at(&polynomial, &complete, work)?.is_eq();
            complete.pop();
            if accepted {
                insert_root(&mut roots, candidate, work)?;
            }
        }
    }
    separate_neighbors(&mut roots, work)?;
    Ok(roots)
}

pub(super) fn sector_sample(
    left: Option<&RealAlgebraic>,
    right: Option<&RealAlgebraic>,
    work: &Work,
) -> Result<RealAlgebraic, GeometryError> {
    let rational = match (left, right) {
        (None, None) => BigRational::zero(),
        (Some(left), None) => left.isolating_interval().upper() + BigRational::one(),
        (None, Some(right)) => right.isolating_interval().lower() - BigRational::one(),
        (Some(left), Some(right)) => {
            let upper = left.isolating_interval().upper();
            let lower = right.isolating_interval().lower();
            debug_assert!(upper <= lower);
            (upper + lower) / BigInt::from(2)
        }
    };
    Ok(RealAlgebraic::from_rational_with_limits(
        rational,
        work.algebraic(),
    )?)
}

fn specialized_degree(
    polynomial: &Polynomial,
    variable: &Symbol,
    sample: &[(Symbol, RealAlgebraic)],
    work: &mut Work,
) -> Result<Option<u32>, GeometryError> {
    for (power, coefficient) in coefficients(polynomial, variable).into_iter().rev() {
        if !sign_at(&coefficient, sample, work)?.is_eq() {
            return Ok(Some(power));
        }
    }
    Ok(None)
}

// At each coordinate the first nonzero Taylor coefficient is its Lazard
// quotient at the sample, up to a nonzero factorial. Later differentiation
// commutes with earlier specialization, so the jet stays rational.
fn valuation_jet(
    polynomial: &Polynomial,
    sample: &[(Symbol, RealAlgebraic)],
    work: &mut Work,
) -> Result<Polynomial, GeometryError> {
    let mut jet = polynomial.clone();
    for (index, (variable, _)) in sample.iter().enumerate() {
        if degree(&jet, variable) == 0 {
            continue;
        }
        while vanishes_after_specialization(&jet, &sample[..=index], work)? {
            work.step(jet.term_count())?;
            jet = derivative(&jet, variable);
            if jet.is_zero() {
                return Err(GeometryError::Invariant("zero Lazard valuation jet"));
            }
        }
    }
    Ok(jet)
}

fn insert_root(
    roots: &mut Vec<RealAlgebraic>,
    root: RealAlgebraic,
    work: &mut Work,
) -> Result<(), GeometryError> {
    let (mut lower, mut upper) = (0, roots.len());
    while lower < upper {
        work.step(1)?;
        let middle = lower + (upper - lower) / 2;
        match root.compare_with_limits(&roots[middle], work.algebraic())? {
            Ordering::Less => upper = middle,
            Ordering::Equal => return Ok(()),
            Ordering::Greater => lower = middle + 1,
        }
    }
    roots.insert(lower, root);
    Ok(())
}

fn separate_neighbors(roots: &mut [RealAlgebraic], work: &mut Work) -> Result<(), GeometryError> {
    let limit = work.algebraic().max_refinements;
    for index in 1..roots.len() {
        let (left, right) = roots.split_at_mut(index);
        let (left, right) = (&mut left[index - 1], &mut right[0]);
        let mut used = 0;
        while left.isolating_interval().upper() > right.isolating_interval().lower() {
            if used >= limit {
                return Err(exceeded(GeometryResource::Refinements, limit));
            }
            work.step(1)?;
            left.refine_with_limits(work.algebraic())?;
            right.refine_with_limits(work.algebraic())?;
            used += 1;
        }
    }
    Ok(())
}
