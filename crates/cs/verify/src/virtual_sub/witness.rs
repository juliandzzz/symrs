//! Exact witness materialization after symbolic virtual substitution.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::Symbol;
use symrs::math::real_geometry::formula::{PolyConstraint, RealFormula};
use symrs::math::solving::real_algebraic::{RealAlgebraic, real_roots_with_limits};
use symrs_algebra::UniPolynomial;

use super::polynomials::{Work, constant_value};
use super::signs::substitute_atom;
use super::test_points::{Branch, Root, TestPoint, TestSet};
use super::{Result, VsError, VsLimits, VsResource};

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
    let mut work = Work::new(limits);
    let mut tests = TestSet::default();
    for constraint in constraints {
        let polynomial = constraint.polynomial();
        if polynomial.variables().iter().any(|other| other != variable) {
            return Err(VsError::NotUnivariate);
        }
        tests.insert(polynomial, variable, &mut work)?;
    }

    'points: for point in tests.points() {
        work.charge(1)?;
        if let Some(root) = point.root() {
            match root.guard {
                RealFormula::True => {}
                RealFormula::False => continue 'points,
                _ => unreachable!("guards of rational roots are decided"),
            }
        }
        for constraint in constraints {
            work.charge(1)?;
            let parts = tests.coefficients(constraint.polynomial());
            match substitute_atom(constraint, parts, point, &mut work)? {
                RealFormula::True => {}
                RealFormula::False => continue 'points,
                _ => unreachable!("virtual signs of rational coefficients are decided"),
            }
        }
        return materialize(point, constraints, &tests, variable, &mut work).map(Some);
    }
    Ok(None)
}

fn materialize(
    point: TestPoint<'_>,
    constraints: &[PolyConstraint],
    tests: &TestSet<'_>,
    variable: &Symbol,
    work: &mut Work,
) -> Result<RealAlgebraic> {
    if let TestPoint::At(root) = point {
        return materialize_root(root, variable, work);
    }
    let polynomials = constraints
        .iter()
        .map(|atom| {
            let parts = tests.coefficients(atom.polynomial());
            work.charge(parts.len())?;
            Ok((
                UniPolynomial::from_coefficients(parts.iter().map(constant_value)),
                atom,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    match point {
        TestPoint::NegativeInfinity => leftmost_sector(&polynomials, work),
        TestPoint::RightOf(root) => {
            let root = materialize_root(root, variable, work)?;
            right_sector(root, &polynomials, work)
        }
        TestPoint::At(_) => unreachable!("exact sections do not require sector sampling"),
    }
}

fn materialize_root(root: &Root, variable: &Symbol, work: &mut Work) -> Result<RealAlgebraic> {
    let numerator = constant_value(&root.numerator);
    let denominator = constant_value(&root.denominator);
    let Some(radical) = &root.radical else {
        return rational_witness(numerator / denominator, work);
    };
    let discriminant = constant_value(&radical.discriminant);
    if discriminant.is_zero() {
        return rational_witness(numerator / denominator, work);
    }
    let upper = matches!(radical.branch, Branch::Plus) == denominator.is_positive();
    let coefficients = [
        &numerator * &numerator - discriminant,
        -(&numerator * &denominator) * BigInt::from(2),
        &denominator * &denominator,
    ];
    work.charge(coefficients.len())?;
    for coefficient in &coefficients {
        work.rational(coefficient)?;
    }
    let polynomial = UniPolynomial::from_coefficients(coefficients).to_polynomial(variable);
    let roots = real_roots_with_limits(&polynomial, work.limits.algebraic)?;
    assert_eq!(roots.len(), 2, "positive discriminant gives two roots");
    Ok(roots
        .into_iter()
        .nth(usize::from(upper))
        .expect("selected quadratic branch"))
}

fn leftmost_sector(
    polynomials: &[(UniPolynomial, &PolyConstraint)],
    work: &mut Work,
) -> Result<RealAlgebraic> {
    let zero = BigRational::zero();
    if satisfies_at(polynomials, &zero, work)? {
        return rational_witness(zero, work);
    }
    let mut bound = zero;
    for (polynomial, _) in polynomials {
        if let Some((leading, rest)) = polynomial.coefficients().split_last() {
            work.charge(rest.len())?;
            for coefficient in rest {
                let ratio = (coefficient / leading).abs();
                work.rational(&ratio)?;
                bound = bound.max(ratio);
            }
        }
    }
    // Strictly below every real root by Cauchy's bound.
    rational_witness(-bound - BigInt::from(2), work)
}

fn right_sector(
    mut root: RealAlgebraic,
    polynomials: &[(UniPolynomial, &PolyConstraint)],
    work: &mut Work,
) -> Result<RealAlgebraic> {
    let rational = root.exact_rational();
    let mut epsilon = BigRational::one();
    let limit = work.limits.algebraic.max_refinements;
    for attempt in 0..=limit {
        let sample = match &rational {
            Some(value) => value + &epsilon,
            None => root.isolating_interval().upper().clone(),
        };
        work.rational(&sample)?;
        if satisfies_at(polynomials, &sample, work)? {
            return rational_witness(sample, work);
        }
        if attempt != limit {
            if rational.is_some() {
                epsilon /= BigInt::from(2);
            } else {
                root.refine_with_limits(work.limits.algebraic)?;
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
        work.charge(polynomial.coefficients().len().max(1))?;
        let value = polynomial.evaluate(sample);
        work.rational(&value)?;
        if !constraint.holds(value.cmp(&BigRational::zero())) {
            return Ok(false);
        }
    }
    Ok(true)
}

fn rational_witness(value: BigRational, work: &Work) -> Result<RealAlgebraic> {
    work.rational(&value)?;
    Ok(RealAlgebraic::from_rational_with_limits(
        value,
        work.limits.algebraic,
    )?)
}
