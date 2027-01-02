//! Exact witness materialization after symbolic virtual substitution.

use super::roots::Root;
use super::signs::substitute_atom;
use super::test_points::{TestPoint, TestSet};
use super::{Result, VsError, VsLimits, VsResource};
use crate::Symbol;
use crate::math::solving::real_algebraic::{
    RealAlgebraic, RealAlgebraicLimits, real_roots_with_limits,
};
use crate::math::solving::real_geometry::formula::{Matrix, PolyConstraint};
use crate::math::solving::real_geometry::limits::Work;
use crate::math::solving::real_geometry::polynomials::constant_value;
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::UniPolynomial;

/// Searches an exact univariate conjunction using virtual substitution.
///
/// `Ok(None)` proves infeasibility in the supported fragment. A satisfying
/// root is materialized as a certified algebraic number; a satisfying open
/// sector is represented by a rational. No root isolation is used to decide
/// whether a virtual sample satisfies the conjunction.
///
/// # Errors
///
/// Returns an error for additional variables, unsupported atoms, exhausted
/// bounds, or failed exact witness materialization. None of these imply
/// infeasibility.
pub fn find_univariate_witness(
    constraints: &[PolyConstraint],
    variable: &Symbol,
    limits: VsLimits,
) -> Result<Option<RealAlgebraic>> {
    symrs_core::check_cancelled()?;
    let mut work = limits.work();
    let mut tests = TestSet::default();
    for constraint in constraints {
        symrs_core::check_cancelled()?;
        let polynomial = constraint.polynomial();
        if polynomial.variables().iter().any(|other| other != variable) {
            return Err(VsError::NotUnivariate);
        }
        tests.insert(polynomial, variable, limits, &mut work)?;
    }

    'points: for (point, guard) in tests.points() {
        work.step(1)?;
        match guard {
            None | Some(Matrix::Constant(true)) => {}
            Some(Matrix::Constant(false)) => continue,
            Some(_) => unreachable!("guards of rational roots are decided"),
        }
        for constraint in constraints {
            work.step(1)?;
            let parts = tests.coefficients(constraint.polynomial());
            match substitute_atom(constraint, parts, point, &mut work)? {
                Matrix::Constant(true) => {}
                Matrix::Constant(false) => continue 'points,
                _ => unreachable!("virtual signs of rational coefficients are decided"),
            }
        }
        return materialize(
            point,
            constraints,
            &tests,
            variable,
            limits.algebraic,
            &mut work,
        )
        .map(Some);
    }
    Ok(None)
}

fn materialize(
    point: TestPoint<'_>,
    constraints: &[PolyConstraint],
    tests: &TestSet<'_>,
    variable: &Symbol,
    algebraic: RealAlgebraicLimits,
    work: &mut Work,
) -> Result<RealAlgebraic> {
    if let TestPoint::At(root, minus) = point {
        return materialize_root(root, minus, variable, algebraic, work);
    }
    let polynomials = constraints
        .iter()
        .map(|atom| {
            let parts = tests.coefficients(atom.polynomial());
            let degree = parts.last_key_value().map_or(0, |(&d, _)| d);
            work.step(parts.len())?;
            let coefficients = (0..=degree).map(|k| {
                parts.get(&k).map_or_else(BigRational::zero, |p| {
                    constant_value(p).expect("univariate coefficient")
                })
            });
            Ok((UniPolynomial::from_coefficients(coefficients), atom))
        })
        .collect::<Result<Vec<_>>>()?;
    match point {
        TestPoint::NegativeInfinity => leftmost_sector(&polynomials, algebraic, work),
        TestPoint::RightOf(root, minus) => {
            let root = materialize_root(root, minus, variable, algebraic, work)?;
            right_sector(root, &polynomials, algebraic, work)
        }
        TestPoint::At(..) => unreachable!("sections handled above"),
    }
}

fn materialize_root(
    root: &Root,
    minus: bool,
    variable: &Symbol,
    algebraic: RealAlgebraicLimits,
    work: &mut Work,
) -> Result<RealAlgebraic> {
    let numerator = constant_value(&root.numerator).expect("univariate numerator");
    let denominator = constant_value(&root.denominator).expect("univariate denominator");
    let Some(radical) = &root.radicand else {
        return rational_witness(numerator / denominator, algebraic, work);
    };
    let discriminant = constant_value(radical).expect("univariate discriminant");
    if discriminant.is_zero() {
        return rational_witness(numerator / denominator, algebraic, work);
    }
    let upper = minus == denominator.is_negative();
    let coefficients = [
        &numerator * &numerator - discriminant,
        -(&numerator * &denominator) * BigInt::from(2),
        &denominator * &denominator,
    ];
    work.step(coefficients.len())?;
    for coefficient in &coefficients {
        work.validate_bits(coefficient.numer().bits().max(coefficient.denom().bits()))?;
    }
    let polynomial = UniPolynomial::from_coefficients(coefficients).to_polynomial(variable);
    let roots = real_roots_with_limits(&polynomial, algebraic)?;
    assert_eq!(roots.len(), 2, "positive discriminant gives two roots");
    Ok(roots
        .into_iter()
        .nth(usize::from(upper))
        .expect("selected quadratic branch"))
}

fn leftmost_sector(
    polynomials: &[(UniPolynomial, &PolyConstraint)],
    algebraic: RealAlgebraicLimits,
    work: &mut Work,
) -> Result<RealAlgebraic> {
    let zero = BigRational::zero();
    if satisfies_at(polynomials, &zero, work)? {
        return rational_witness(zero, algebraic, work);
    }
    let mut bound = zero;
    for (polynomial, _) in polynomials {
        if let Some((leading, rest)) = polynomial.coefficients().split_last() {
            work.step(rest.len())?;
            for coefficient in rest {
                let ratio = (coefficient / leading).abs();
                work.validate_bits(ratio.numer().bits().max(ratio.denom().bits()))?;
                bound = bound.max(ratio);
            }
        }
    }
    // Strictly below every real root by Cauchy's bound.
    rational_witness(-bound - BigInt::from(2), algebraic, work)
}

fn right_sector(
    mut root: RealAlgebraic,
    polynomials: &[(UniPolynomial, &PolyConstraint)],
    algebraic: RealAlgebraicLimits,
    work: &mut Work,
) -> Result<RealAlgebraic> {
    let rational = root.exact_rational();
    let mut epsilon = BigRational::one();
    let limit = algebraic.max_refinements;
    for attempt in 0..=limit {
        symrs_core::check_cancelled()?;
        let sample = match &rational {
            Some(value) => value + &epsilon,
            None => root.isolating_interval().upper().clone(),
        };
        work.validate_bits(sample.numer().bits().max(sample.denom().bits()))?;
        if satisfies_at(polynomials, &sample, work)? {
            return rational_witness(sample, algebraic, work);
        }
        if attempt != limit {
            if rational.is_some() {
                epsilon /= BigInt::from(2);
            } else {
                root.refine_with_limits(algebraic)?;
            }
        }
    }
    Err(VsError::ResourceLimit {
        resource: VsResource::WitnessRefinements,
        limit: limit as u64,
    })
}

fn satisfies_at(
    polynomials: &[(UniPolynomial, &PolyConstraint)],
    sample: &BigRational,
    work: &mut Work,
) -> Result<bool> {
    for (polynomial, constraint) in polynomials {
        work.step(polynomial.coefficients().len().max(1))?;
        let value = polynomial.evaluate(sample);
        work.validate_bits(value.numer().bits().max(value.denom().bits()))?;
        if !constraint.holds(value.cmp(&BigRational::zero())) {
            return Ok(false);
        }
    }
    Ok(true)
}

fn rational_witness(
    value: BigRational,
    algebraic: RealAlgebraicLimits,
    work: &Work,
) -> Result<RealAlgebraic> {
    work.validate_bits(value.numer().bits().max(value.denom().bits()))?;
    Ok(RealAlgebraic::from_rational_with_limits(value, algebraic)?)
}
