use std::{borrow::Cow, cmp::Ordering};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::math::solving::real_algebraic::RealAlgebraic;
use crate::{Polynomial, Symbol};

use super::algebraic::{fiber_roots, sign_at, vanishes_after_specialization};
use super::limits::{GeometryError, GeometryResource, Work, exceeded};
use super::polynomials::{coefficients, degree};

pub(super) struct Stack {
    pub(super) roots: Vec<RealAlgebraic>,
    signs: Vec<Fiber>,
}

struct Fiber {
    degree: usize,
    leading: Ordering,
    sections: Vec<usize>,
}

impl Stack {
    /// Stack positions alternate sectors (even) and sections (odd). At both
    /// ends the leading term determines the sign. Between roots, parity is
    /// known if all roots are simple; otherwise request exact evaluation.
    pub(super) fn sign(&self, basis: usize, position: usize) -> Option<Ordering> {
        let f = &self.signs[basis];
        let left = f.sections.partition_point(|&root| root < position);
        if f.sections.get(left) == Some(&position) {
            return Some(Ordering::Equal);
        }
        let crossings = if left == 0 {
            f.degree
        } else if left == f.sections.len() {
            0
        } else if f.degree == f.sections.len() {
            f.degree - left
        } else {
            return None;
        };
        Some(if crossings.is_multiple_of(2) {
            f.leading
        } else {
            f.leading.reverse()
        })
    }
}

/// Record each accepted section’s incidence with the basis as roots merge.
pub(super) fn stack_roots(
    polynomials: &[Polynomial],
    variable: &Symbol,
    sample: &[(Symbol, RealAlgebraic)],
    work: &mut Work,
) -> Result<Stack, GeometryError> {
    let mut sections = Vec::new();
    let mut signs = Vec::with_capacity(polynomials.len());
    for (index, polynomial) in polynomials.iter().enumerate() {
        crate::check_cancelled()?;
        let leading = specialized_leading(polynomial, variable, sample, work)?;
        let (degree, sign) = leading.unwrap_or((0, Ordering::Equal));
        signs.push(Fiber {
            degree: degree as usize,
            leading: sign,
            sections: Vec::new(),
        });
        let (polynomial, degree) = match leading {
            Some((0, _)) => continue,
            Some((degree, _)) => (Cow::Borrowed(polynomial), degree),
            None => {
                work.note_nullification();
                let jet = valuation_jet(polynomial, sample, work)?;
                match specialized_leading(&jet, variable, sample, work)? {
                    Some((0, _)) => continue,
                    Some((degree, _)) => (Cow::Owned(jet), degree),
                    None => return Err(GeometryError::Invariant("zero Lazard evaluation")),
                }
            }
        };
        for root in fiber_roots(&polynomial, variable, degree, sample, work)? {
            insert_root(&mut sections, root, index, work)?;
        }
    }
    let mut roots = Vec::with_capacity(sections.len());
    for (i, (root, indices)) in sections.into_iter().enumerate() {
        roots.push(root);
        for index in indices {
            signs[index].sections.push(2 * i + 1);
        }
    }
    separate_neighbors(&mut roots, work)?;
    Ok(Stack { roots, signs })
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

fn specialized_leading(
    polynomial: &Polynomial,
    variable: &Symbol,
    sample: &[(Symbol, RealAlgebraic)],
    work: &mut Work,
) -> Result<Option<(u32, Ordering)>, GeometryError> {
    for (power, coefficient) in coefficients(polynomial, variable).into_iter().rev() {
        let sign = sign_at(&coefficient, sample, work)?;
        if !sign.is_eq() {
            return Ok(Some((power, sign)));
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
            jet = jet.partial_derivative(variable);
            if jet.is_zero() {
                return Err(GeometryError::Invariant("zero Lazard valuation jet"));
            }
        }
    }
    Ok(jet)
}

fn insert_root(
    roots: &mut Vec<(RealAlgebraic, Vec<usize>)>,
    root: RealAlgebraic,
    index: usize,
    work: &mut Work,
) -> Result<(), GeometryError> {
    let (mut lower, mut upper) = (0, roots.len());
    while lower < upper {
        work.step(1)?;
        let middle = lower + (upper - lower) / 2;
        match root.compare_with_limits(&roots[middle].0, work.algebraic())? {
            Ordering::Less => upper = middle,
            Ordering::Equal => {
                roots[middle].1.push(index);
                return Ok(());
            }
            Ordering::Greater => lower = middle + 1,
        }
    }
    roots.insert(lower, (root, vec![index]));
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
