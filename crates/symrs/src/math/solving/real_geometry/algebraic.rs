use std::{
    cmp::Ordering,
    collections::{BTreeMap, BTreeSet},
};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::polynomial::canonical_support;
use symrs_algebra::{
    FactorizationLimits, FactorizationOutcome, discriminant_with_limits,
    factor_univariate_polynomial_with_limits, resultant_with_limits, subresultant_gcd,
};

use crate::math::solving::real_algebraic::{RealAlgebraic, real_roots_with_limits};
use crate::{Polynomial, Symbol};

use super::limits::{GeometryError, GeometryResource, Work, exceeded};
use super::polynomials::{
    add, coefficients, constant_value, degree, dense, from_terms, rename, support,
};

pub(super) fn sign_at(
    polynomial: &Polynomial,
    sample: &[(Symbol, RealAlgebraic)],
    work: &mut Work,
) -> Result<Ordering, GeometryError> {
    let mut point = Specialization::new(polynomial, sample, work)?;
    if let Some(value) = constant_value(&point.polynomial) {
        return Ok(value.cmp(&BigRational::zero()));
    }
    if let Some(variable) = support(&point.polynomial)
        .into_iter()
        .find(|v| !point.sections.contains_key(v))
    {
        return Err(GeometryError::MissingVariable(variable));
    }
    let mut separation = None;
    let max_refinements = work.algebraic().max_refinements;
    for refinement in 0..=max_refinements {
        crate::check_cancelled()?;
        let range = point.range(work)?;
        if range.0.is_positive() {
            return Ok(Ordering::Greater);
        }
        if range.1.is_negative() {
            return Ok(Ordering::Less);
        }
        if range.0.is_zero() && range.1.is_zero() {
            return Ok(Ordering::Equal);
        }
        // Exact zero detection complements (rather than limits) interval refinement.
        if refinement == max_refinements.min(3) {
            if point.sections.len() == 1 {
                if point.vanishes_univariately(work)? {
                    return Ok(Ordering::Equal);
                }
            } else {
                let probe = point.fresh_probe();
                let norm = point.perturbed_norm(&probe, work)?;
                separation = Some(zero_separation(&norm, &probe));
            }
        }
        if let Some(gap) = &separation
            && range.0 > -gap
            && &range.1 < gap
        {
            return Ok(Ordering::Equal);
        }
        if refinement != max_refinements {
            for value in point.sections.values_mut() {
                value.refine_with_limits(work.algebraic())?;
            }
        }
    }
    Err(exceeded(GeometryResource::Refinements, max_refinements))
}

/// Tests whether specializing the assigned coordinates kills all coefficients
/// of the polynomial in its remaining coordinates, including dependent sections.
pub(super) fn vanishes_after_specialization(
    polynomial: &Polynomial,
    sample: &[(Symbol, RealAlgebraic)],
    work: &mut Work,
) -> Result<bool, GeometryError> {
    let point = Specialization::new(polynomial, sample, work)?;
    work.step(point.polynomial.term_count().max(1))?;
    if point.sections.is_empty() {
        return Ok(point.polynomial.is_zero());
    }
    let variables = point.polynomial.variables();
    let (assigned, unassigned): (Vec<_>, Vec<_>) =
        (0..variables.len()).partition(|&index| point.sections.contains_key(&variables[index]));
    let names: Vec<_> = assigned
        .iter()
        .map(|&index| variables[index].clone())
        .collect();
    let mut groups = BTreeMap::<_, Vec<_>>::new();
    for (powers, value) in point.polynomial.terms() {
        let key: Vec<_> = unassigned.iter().map(|&index| powers[index]).collect();
        let powers: Vec<_> = assigned.iter().map(|&index| powers[index]).collect();
        groups.entry(key).or_default().push((powers, value.clone()));
    }
    let sections: Vec<_> = point.sections.into_iter().collect();
    for terms in groups.into_values() {
        if !sign_at(&from_terms(&names, terms), &sections, work)?.is_eq() {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Isolate the specialized fiber directly at rational samples. A norm over
/// algebraic sections also contains roots from other conjugates, which must
/// be filtered on the selected fiber before lifting.
pub(super) fn fiber_roots(
    polynomial: &Polynomial,
    variable: &Symbol,
    degree_on_fiber: u32,
    sample: &[(Symbol, RealAlgebraic)],
    work: &mut Work,
) -> Result<Vec<RealAlgebraic>, GeometryError> {
    let point = Specialization::new(polynomial, sample, work)?;
    let rational = point.sections.is_empty();
    let expected = if rational {
        None
    } else if degree_on_fiber == 1 {
        Some(1)
    } else if degree_on_fiber == 2 && degree(&point.polynomial, variable) == 2 {
        let discriminant =
            discriminant_with_limits(&point.polynomial, variable, work.elimination())?;
        match sign_at(&discriminant, sample, work)? {
            Ordering::Less => return Ok(Vec::new()),
            Ordering::Equal => Some(1),
            Ordering::Greater => Some(2),
        }
    } else {
        None
    };
    let eliminant = if rational {
        point.polynomial
    } else {
        point.fiber_eliminant(work)?
    };
    // A Lazard jet retains its ambient axes; root isolation requires a univariate ring.
    let eliminant = canonical_support(eliminant);
    let d = degree(&eliminant, variable);
    if d == 0 {
        return Err(GeometryError::Invariant(
            "positive-degree fiber has a constant eliminant",
        ));
    }
    work.step(d as usize)?;
    let mut candidates = if rational || d <= 2 {
        real_roots_with_limits(&eliminant, work.algebraic())?
    } else {
        factored_roots(&eliminant, work)?
    };
    for candidate in &mut candidates {
        crate::check_cancelled()?;
        if let Some(value) = exact_rational(candidate, work)? {
            *candidate = RealAlgebraic::from_rational_with_limits(value, work.algebraic())?;
        }
    }
    if rational {
        return Ok(candidates);
    }
    if let Some(expected) = expected {
        return select_by_count(candidates, expected, polynomial, variable, sample, work);
    }
    let mut complete = sample.to_vec();
    let mut roots = Vec::new();
    for candidate in candidates {
        complete.push((variable.clone(), candidate.clone()));
        if sign_at(polynomial, &complete, work)?.is_eq() {
            roots.push(candidate);
        }
        complete.pop();
    }
    Ok(roots)
}

// The distinct norm roots include every root on the chosen fiber. When the
// exact real count is known, excluding wrong conjugates is sufficient: no
// costly perturbed norm is needed to prove zero on the remaining sections.
fn select_by_count(
    candidates: Vec<RealAlgebraic>,
    expected: usize,
    polynomial: &Polynomial,
    variable: &Symbol,
    sample: &[(Symbol, RealAlgebraic)],
    work: &mut Work,
) -> Result<Vec<RealAlgebraic>, GeometryError> {
    if candidates.len() == expected {
        return Ok(candidates);
    }
    let mut complete = sample.to_vec();
    let mut active = Vec::new();
    for root in candidates {
        complete.push((variable.clone(), root.clone()));
        let point = Specialization::new(polynomial, &complete, work)?;
        complete.pop();
        active.push((root, point));
    }
    let limit = work.algebraic().max_refinements;
    for refinement in 0..=limit {
        crate::check_cancelled()?;
        let mut i = 0;
        while i < active.len() && active.len() > expected {
            let point = &mut active[i].1;
            if refinement > 0 {
                for value in point.sections.values_mut() {
                    value.refine_with_limits(work.algebraic())?;
                }
            }
            let (lo, hi) = point.range(work)?;
            if lo.is_positive() || hi.is_negative() {
                active.swap_remove(i);
            } else {
                i += 1;
            }
        }
        match active.len().cmp(&expected) {
            Ordering::Equal => return Ok(active.into_iter().map(|(root, _)| root).collect()),
            Ordering::Less => return Err(GeometryError::Invariant("fiber norm lost real roots")),
            Ordering::Greater => {}
        }
    }
    Err(exceeded(GeometryResource::Refinements, limit))
}

// A norm can include entire unrelated conjugate fibers. Keep only the
// irreducible defining factor of each section for subsequent norm computations.
fn factored_roots(
    eliminant: &Polynomial,
    work: &Work,
) -> Result<Vec<RealAlgebraic>, GeometryError> {
    let factors = match factor_univariate_polynomial_with_limits(
        eliminant,
        FactorizationLimits::unbounded(),
    )? {
        FactorizationOutcome::Complete(factors) => factors,
        FactorizationOutcome::ResourceExhausted(limit) => {
            return Err(GeometryError::FactorizationLimit(limit));
        }
        _ => return Err(GeometryError::Invariant("invalid univariate fiber norm")),
    };
    let mut roots = Vec::new();
    for factor in factors.factors() {
        roots.extend(real_roots_with_limits(
            factor.polynomial(),
            work.algebraic(),
        )?);
    }
    Ok(roots)
}

fn exact_rational(
    value: &RealAlgebraic,
    work: &Work,
) -> Result<Option<BigRational>, GeometryError> {
    let defining = value.defining_polynomial();
    let variable = &defining.variables()[0];
    let defining = dense(defining, variable, work)?;
    let interval = value.isolating_interval();
    let midpoint = (interval.lower() + interval.upper()) / BigInt::from(2);
    if defining.evaluate(&midpoint).is_zero() {
        return Ok(Some(midpoint));
    }
    if value.is_zero() {
        return Ok(Some(BigRational::zero()));
    }
    if defining.degree() == Some(1) {
        return Ok(Some(-defining.coefficient(0) / defining.coefficient(1)));
    }
    if defining.degree() == Some(2) {
        let a = defining.coefficient(2);
        let b = defining.coefficient(1);
        let c = defining.coefficient(0);
        let discriminant = &b * &b - &a * c * BigInt::from(4);
        if discriminant.is_negative() {
            return Ok(None);
        }
        let root = BigRational::new(discriminant.numer().sqrt(), discriminant.denom().sqrt());
        if &root * &root == discriminant {
            let denominator = a * BigInt::from(2);
            for numerator in [-&b - &root, -&b + &root] {
                let rational = numerator / &denominator;
                if interval.contains(&rational) {
                    return Ok(Some(rational));
                }
            }
        }
    }
    Ok(None)
}

struct Specialization {
    polynomial: Polynomial,
    sections: BTreeMap<Symbol, RealAlgebraic>,
}

impl Specialization {
    fn new(
        polynomial: &Polynomial,
        sample: &[(Symbol, RealAlgebraic)],
        work: &mut Work,
    ) -> Result<Self, GeometryError> {
        work.validate_polynomial(polynomial)?;
        let used = support(polynomial);
        let mut rational = BTreeMap::new();
        let mut sections = BTreeMap::new();
        for (variable, value) in sample
            .iter()
            .filter(|(variable, _)| used.contains(variable))
        {
            if let Some(value) = exact_rational(value, work)? {
                rational.insert(variable, value);
            } else {
                sections.insert(variable.clone(), value.clone());
            }
        }
        let polynomial = if rational.is_empty() {
            polynomial.clone()
        } else {
            let mut terms = Vec::new();
            for (powers, coefficient) in polynomial.terms() {
                let mut coefficient = coefficient.clone();
                let mut powers = powers.to_vec();
                for (variable, exponent) in polynomial.variables().iter().zip(&mut powers) {
                    if let Some(value) = rational.get(variable) {
                        coefficient *= rational_power(value, *exponent, work)?;
                        *exponent = 0;
                    }
                }
                terms.push((powers, coefficient));
            }
            from_terms(polynomial.variables(), terms)
        };
        let used = support(&polynomial);
        sections.retain(|variable, _| used.contains(variable));
        work.validate_polynomial(&polynomial)?;
        Ok(Self {
            polynomial,
            sections,
        })
    }

    fn vanishes_univariately(&self, work: &mut Work) -> Result<bool, GeometryError> {
        let (variable, value) = self
            .sections
            .first_key_value()
            .expect("one algebraic coordinate");
        let defining = rename(value.defining_polynomial(), |_| variable.clone());
        let f = dense(&self.polynomial, variable, work)?;
        let g = dense(&defining, variable, work)?;
        let left_degree = f.degree().expect("nonconstant sign polynomial");
        let right_degree = g.degree().expect("nonconstant root certificate");
        work.step((left_degree + 1).saturating_mul(right_degree + 1))?;
        let (_, remainder) = f.div_rem(&g).expect("nonzero root certificate");
        work.validate_bits(remainder.coefficient_bits())?;
        let Some(degree) = remainder.degree() else {
            return Ok(true);
        };
        if degree == 0 {
            return Ok(false);
        }
        work.step((degree + right_degree).saturating_pow(3))?;
        let common = subresultant_gcd(&defining, &remainder.to_polynomial(variable), variable)?;
        work.validate_polynomial(&common)?;
        for root in real_roots_with_limits(&common, work.algebraic())? {
            if value.equals_with_limits(&root, work.algebraic())? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn fiber_eliminant(&self, work: &mut Work) -> Result<Polynomial, GeometryError> {
        let regular = self.norm(self.polynomial.clone(), work)?;
        if !regular.is_zero() {
            return Ok(regular);
        }
        // The lowest nonzero probe coefficient omits identically-zero conjugate
        // fibers but retains every root of every nonzero specialized fiber.
        let probe = self.fresh_probe();
        let norm = self.perturbed_norm(&probe, work)?;
        Ok(coefficients(&norm, &probe)
            .into_values()
            .next()
            .expect("a perturbed norm cannot vanish"))
    }

    fn fresh_probe(&self) -> Symbol {
        let occupied = self.polynomial.variables();
        (0..)
            .map(|i| Symbol::new(format!("$geometry_probe_{i}")))
            .find(|v| occupied.binary_search(v).is_err())
            .expect("finite occupied variables")
    }

    fn perturbed_norm(&self, probe: &Symbol, work: &mut Work) -> Result<Polynomial, GeometryError> {
        let perturbation = from_terms([probe.clone()], [([1], BigRational::one())]);
        self.norm(add(&perturbation, &self.polynomial, work)?, work)
    }

    fn norm(&self, mut norm: Polynomial, work: &mut Work) -> Result<Polynomial, GeometryError> {
        // Each elimination raises the remaining degrees by the conjugate count.
        // Eliminate small extensions first, not in incidental symbol order.
        let mut sections: Vec<_> = self.sections.iter().collect();
        sections.sort_by_key(|(_, value)| {
            degree(
                value.defining_polynomial(),
                &value.defining_polynomial().variables()[0],
            )
        });
        for (variable, value) in sections {
            if degree(&norm, variable) == 0 {
                continue;
            }
            let defining = rename(value.defining_polynomial(), |_| variable.clone());
            let size = degree(&defining, variable) as usize + degree(&norm, variable) as usize;
            work.step(size.saturating_pow(3))?;
            norm = resultant_with_limits(&defining, &norm, variable, work.elimination())?;
            work.validate_polynomial(&norm)?;
        }
        Ok(norm)
    }

    fn range(&self, work: &mut Work) -> Result<(BigRational, BigRational), GeometryError> {
        let zero = BigRational::zero();
        let mut sum = (zero.clone(), zero);
        for (powers, coefficient) in self.polynomial.terms() {
            work.step(1)?;
            let mut term = (coefficient.clone(), coefficient.clone());
            for (variable, &power) in self
                .polynomial
                .variables()
                .iter()
                .zip(powers)
                .filter(|&(_, &p)| p != 0)
            {
                let interval = self.sections[variable].isolating_interval();
                let a = rational_power(interval.lower(), power, work)?;
                let b = rational_power(interval.upper(), power, work)?;
                let range = if power % 2 == 1 {
                    (a, b)
                } else {
                    let minimum =
                        if interval.lower().is_negative() && interval.upper().is_positive() {
                            BigRational::zero()
                        } else {
                            a.clone().min(b.clone())
                        };
                    (minimum, a.max(b))
                };
                term = product_range(term, range);
            }
            sum.0 += term.0;
            sum.1 += term.1;
            for bound in [&sum.0, &sum.1] {
                work.validate_bits(bound.numer().bits().max(bound.denom().bits()))?;
            }
        }
        Ok(sum)
    }
}

fn product_range(
    a: (BigRational, BigRational),
    b: (BigRational, BigRational),
) -> (BigRational, BigRational) {
    let products = [&a.0 * &b.0, &a.0 * &b.1, &a.1 * &b.0, &a.1 * &b.1];
    (
        products.iter().min().expect("four products").clone(),
        products.into_iter().max().expect("four products"),
    )
}

fn rational_power(
    value: &BigRational,
    power: u32,
    work: &mut Work,
) -> Result<BigRational, GeometryError> {
    work.step(1)?;
    if power == 0 {
        return Ok(BigRational::one());
    }
    work.validate_bits(
        value
            .numer()
            .bits()
            .max(value.denom().bits())
            .saturating_mul(u64::from(power)),
    )?;
    let power =
        i32::try_from(power).map_err(|_| exceeded(GeometryResource::Degree, i32::MAX as usize))?;
    Ok(value.pow(power))
}

fn zero_separation(norm: &Polynomial, probe: &Symbol) -> BigRational {
    let coefficients = coefficients(norm, probe);
    let mut values = coefficients.values().map(|coefficient| {
        constant_value(coefficient)
            .expect("sign norm has only the probe variable")
            .abs()
    });
    let first = values.next().expect("perturbed norm is nonzero");
    let maximum = values.max().unwrap_or_else(BigRational::zero);
    // Apply the Cauchy upper bound to the reciprocal of the zero-stripped polynomial.
    &first / (&first + maximum)
}

pub(super) fn distinct_variables(
    variables: impl IntoIterator<Item = Symbol>,
) -> Result<BTreeSet<Symbol>, GeometryError> {
    let mut names = BTreeSet::new();
    for variable in variables {
        if !names.insert(variable.clone()) {
            return Err(GeometryError::DuplicateVariable(variable));
        }
    }
    Ok(names)
}
