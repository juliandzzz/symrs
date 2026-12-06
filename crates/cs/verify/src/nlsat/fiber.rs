//! Exact univariate sections and rational sector samples for NLSAT.

use std::{cmp::Ordering, collections::BTreeMap};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs::math::real_geometry::formula::{RealFormula, RelationOp};
use symrs::math::real_geometry::{GeometryError, GeometryResource};
use symrs::math::solving::real_algebraic::{
    RealAlgebraic, RealAlgebraicLimits, real_roots_with_limits,
};
use symrs::{Expr, Polynomial, Symbol};
use symrs_algebra::resultant_with_limits;

use super::NlsatLimits;

/// Distinct roots in ascending order. A nullified fiber makes no cuts.
pub(super) fn roots(
    polynomial: &Polynomial,
    variable: &Symbol,
    prefix: &[(Symbol, RealAlgebraic)],
    limits: NlsatLimits,
) -> Result<Vec<RealAlgebraic>, GeometryError> {
    let Ok(column) = polynomial.variables().binary_search(variable) else {
        return Ok(Vec::new());
    };
    if polynomial.terms().all(|(powers, _)| powers[column] == 0) {
        return Ok(Vec::new());
    }
    assert!(!prefix.iter().any(|(symbol, _)| symbol == variable));
    let polynomial = specialize_rationals(polynomial, variable, prefix, limits)?;
    let Ok(column) = polynomial.variables().binary_search(variable) else {
        return Ok(Vec::new());
    };
    if polynomial.variables().len() == 1 {
        return Ok(real_roots_with_limits(&polynomial, limits.algebraic)?);
    }
    if !has_positive_degree(&polynomial, column, prefix, limits)? {
        return Ok(Vec::new());
    }

    let eliminant = fiber_eliminant(&polynomial, prefix, limits)?;
    let mut assignment = prefix.to_vec();
    assert_eq!(eliminant.variables(), std::slice::from_ref(variable));
    let mut selected = Vec::new();
    for candidate in real_roots_with_limits(&eliminant, limits.algebraic)? {
        assignment.push((variable.clone(), candidate));
        let vanishes = test_sign(&polynomial, RelationOp::Eq, &assignment, limits)?;
        let (_, candidate) = assignment.pop().expect("candidate was just assigned");
        if vanishes {
            selected.push(candidate);
        }
    }
    Ok(selected)
}

pub(super) fn sample_between(
    lower: Option<&RealAlgebraic>,
    upper: Option<&RealAlgebraic>,
    limits: NlsatLimits,
) -> Result<RealAlgebraic, GeometryError> {
    let sample = match (lower, upper) {
        (None, None) => BigRational::zero(),
        (Some(lower), None) => lower.isolating_interval().upper().clone(),
        (None, Some(upper)) => upper.isolating_interval().lower().clone(),
        (Some(lower), Some(upper)) => rational_between(lower, upper, limits.algebraic)?,
    };
    Ok(RealAlgebraic::from_rational_with_limits(
        sample,
        limits.algebraic,
    )?)
}

pub(super) fn sign(
    polynomial: &Polynomial,
    assignment: &[(Symbol, RealAlgebraic)],
    limits: NlsatLimits,
) -> Result<Ordering, GeometryError> {
    if test_sign(polynomial, RelationOp::Eq, assignment, limits)? {
        Ok(Ordering::Equal)
    } else if test_sign(polynomial, RelationOp::Gt, assignment, limits)? {
        Ok(Ordering::Greater)
    } else {
        Ok(Ordering::Less)
    }
}

fn specialize_rationals(
    polynomial: &Polynomial,
    variable: &Symbol,
    prefix: &[(Symbol, RealAlgebraic)],
    limits: NlsatLimits,
) -> Result<Polynomial, GeometryError> {
    validate_polynomial(polynomial, limits)?;
    let variables = polynomial.variables();
    let rationals: Vec<_> = variables
        .iter()
        .enumerate()
        .filter(|&(i, symbol)| {
            symbol != variable && polynomial.terms().any(|(powers, _)| powers[i] != 0)
        })
        .filter_map(|(i, symbol)| {
            let value = &prefix
                .iter()
                .find(|(assigned, _)| assigned == symbol)
                .expect("prefix must assign every non-fiber variable")
                .1;
            rational_value(value).map(|value| (i, value))
        })
        .collect();
    if rationals.is_empty() {
        // `variables()` can contain unused ambient variables after cancellation.
        return Ok(Polynomial::from_expr(&polynomial.to_expr())?);
    }
    let mut terms = BTreeMap::<_, BigRational>::new();
    for (powers, coefficient) in polynomial.terms() {
        let mut powers = powers.to_vec();
        let mut value = coefficient.clone();
        for (i, rational) in &rationals {
            value *= bounded_power(rational, powers[*i], limits)?;
            validate_bits(&value, limits)?;
            powers[*i] = 0;
        }
        let coefficient = terms.entry(powers).or_default();
        *coefficient += value;
        validate_bits(coefficient, limits)?;
    }
    let expression = Expr::add(
        terms
            .into_iter()
            .filter(|(_, coefficient)| !coefficient.is_zero())
            .map(|(powers, coefficient)| monomial(variables, &powers, coefficient, None)),
    );
    Ok(Polynomial::from_expr(&expression)?)
}

fn has_positive_degree(
    polynomial: &Polynomial,
    column: usize,
    prefix: &[(Symbol, RealAlgebraic)],
    limits: NlsatLimits,
) -> Result<bool, GeometryError> {
    let mut terms = BTreeMap::<_, Vec<Expr>>::new();
    for (powers, coefficient) in polynomial.terms().filter(|(powers, _)| powers[column] != 0) {
        terms.entry(powers[column]).or_default().push(monomial(
            polynomial.variables(),
            powers,
            coefficient.clone(),
            Some(column),
        ));
    }
    for terms in terms.into_values().rev() {
        let coefficient = Polynomial::from_expr(&Expr::add(terms))?;
        if !test_sign(&coefficient, RelationOp::Eq, prefix, limits)? {
            return Ok(true);
        }
    }
    Ok(false)
}

fn fiber_eliminant(
    polynomial: &Polynomial,
    prefix: &[(Symbol, RealAlgebraic)],
    limits: NlsatLimits,
) -> Result<Polynomial, GeometryError> {
    let probe = (0..)
        .map(|index| Symbol::new(format!("$nlsat_probe_{index}")))
        .find(|symbol| {
            polynomial.variables().binary_search(symbol).is_err()
                && !prefix.iter().any(|(assigned, _)| assigned == symbol)
        })
        .expect("finitely many occupied symbols");
    let perturbation = Polynomial::from_expr(&Expr::symbol(probe.name()))?;
    let mut norm = polynomial + perturbation;
    for (symbol, value) in prefix {
        if norm.variables().binary_search(symbol).is_err() {
            continue;
        }
        let defining = Polynomial::from_expr(&Expr::add(value.defining_polynomial().terms().map(
            |(powers, coefficient)| {
                monomial(
                    std::slice::from_ref(symbol),
                    powers,
                    coefficient.clone(),
                    None,
                )
            },
        )))?;
        validate_polynomial(&defining, limits)?;
        norm = resultant_with_limits(&defining, &norm, symbol, &limits.elimination)
            .map_err(GeometryError::Elimination)?;
        validate_polynomial(&norm, limits)?;
    }

    // The iterated resultant is, up to scale, the product of (probe + fiber)
    // over all conjugate tuples. The lowest probe coefficient drops exactly
    // the identically-zero conjugate fibers; candidates still need filtering.
    let column = norm
        .variables()
        .binary_search(&probe)
        .expect("norm retains probe");
    let degree = norm
        .terms()
        .map(|(powers, _)| powers[column])
        .min()
        .expect("nonzero perturbed norm");
    let expression = Expr::add(
        norm.terms()
            .filter(|(powers, _)| powers[column] == degree)
            .map(|(powers, coefficient)| {
                monomial(norm.variables(), powers, coefficient.clone(), Some(column))
            }),
    );
    Ok(Polynomial::from_expr(&expression)?)
}

fn rational_between(
    lower: &RealAlgebraic,
    upper: &RealAlgebraic,
    limits: RealAlgebraicLimits,
) -> Result<BigRational, GeometryError> {
    let mut lower = lower.clone();
    let mut upper = upper.clone();
    for refinement in 0..=limits.max_refinements {
        let left = lower.isolating_interval();
        let right = upper.isolating_interval();
        assert!(
            left.lower() < right.upper(),
            "sector bounds must be ordered"
        );
        if left.upper() <= right.lower() {
            return Ok((left.upper() + right.lower()) / BigInt::from(2));
        }
        if refinement == limits.max_refinements {
            break;
        }
        if left.upper() - left.lower() >= right.upper() - right.lower() {
            lower.refine_with_limits(limits)?;
        } else {
            upper.refine_with_limits(limits)?;
        }
    }
    Err(exceeded(
        GeometryResource::Refinements,
        limits.max_refinements as u64,
    ))
}

fn test_sign(
    polynomial: &Polynomial,
    relation: RelationOp,
    assignment: &[(Symbol, RealAlgebraic)],
    limits: NlsatLimits,
) -> Result<bool, GeometryError> {
    match RealFormula::atom(polynomial.clone(), relation).evaluate(assignment, limits.geometry()) {
        Err(error @ (GeometryError::DuplicateVariable(_) | GeometryError::MissingVariable(_))) => {
            panic!("invalid NLSAT assignment: {error}")
        }
        result => result,
    }
}

fn rational_value(value: &RealAlgebraic) -> Option<BigRational> {
    let mut constant = BigRational::zero();
    let mut linear = None;
    for (exponents, coefficient) in value.defining_polynomial().terms() {
        match exponents[0] {
            0 => constant = coefficient.clone(),
            1 => linear = Some(coefficient),
            _ => return value.is_zero().then(BigRational::zero),
        }
    }
    Some(-constant / linear.expect("linear root certificate has a leading term"))
}

fn bounded_power(
    base: &BigRational,
    mut exponent: u32,
    limits: NlsatLimits,
) -> Result<BigRational, GeometryError> {
    let mut result = BigRational::one();
    let mut factor = base.clone();
    while exponent != 0 {
        if exponent & 1 == 1 {
            result *= &factor;
            validate_bits(&result, limits)?;
        }
        exponent >>= 1;
        if exponent != 0 {
            factor = &factor * &factor;
            validate_bits(&factor, limits)?;
        }
    }
    Ok(result)
}

fn monomial(
    variables: &[Symbol],
    powers: &[u32],
    coefficient: BigRational,
    omit: Option<usize>,
) -> Expr {
    Expr::mul(
        std::iter::once(Expr::from_normalized_rational(coefficient)).chain(
            variables
                .iter()
                .zip(powers)
                .enumerate()
                .filter(|(i, (_, power))| **power != 0 && Some(*i) != omit)
                .map(|(_, (variable, &power))| {
                    Expr::pow(Expr::symbol(variable.name()), power)
                        .expect("nonnegative symbol power")
                }),
        ),
    )
}

fn validate_polynomial(polynomial: &Polynomial, limits: NlsatLimits) -> Result<(), GeometryError> {
    let terms = limits.elimination.max_intermediate_terms;
    if polynomial.term_count() > terms {
        return Err(exceeded(GeometryResource::Terms, terms as u64));
    }
    let degree = limits.algebraic.max_degree;
    for (powers, coefficient) in polynomial.terms() {
        if powers.iter().any(|&power| power as usize > degree) {
            return Err(exceeded(GeometryResource::Degree, degree as u64));
        }
        validate_bits(coefficient, limits)?;
    }
    Ok(())
}

fn validate_bits(value: &BigRational, limits: NlsatLimits) -> Result<(), GeometryError> {
    let bits = limits.algebraic.max_coefficient_bits;
    if value.numer().bits().max(value.denom().bits()) > bits {
        return Err(exceeded(GeometryResource::CoefficientBits, bits));
    }
    Ok(())
}

fn exceeded(resource: GeometryResource, limit: u64) -> GeometryError {
    GeometryError::ResourceLimit { resource, limit }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{n, p, pow, sub, v};

    #[test]
    fn filters_conjugate_roots_even_when_other_conjugate_fibers_nullify() {
        let [x, y, z] = ["x", "y", "z"].map(Symbol::new);
        let limits = NlsatLimits::default();
        let quadratic = p(sub(pow(v("x"), 2), n(2)));
        let candidates = roots(&quadratic, &x, &[], limits).unwrap();
        let [negative, positive] = candidates.as_slice() else {
            panic!("expected two roots of x² - 2");
        };
        let polynomial = p(Expr::mul([
            Expr::add([v("x"), v("y")]),
            sub(v("z"), v("x")),
        ]));
        let expected = roots(
            &polynomial,
            &z,
            &[(x.clone(), positive.clone()), (y.clone(), positive.clone())],
            limits,
        )
        .unwrap();
        assert_eq!(expected.len(), 1);
        assert!(expected[0].equals(positive).unwrap());

        let prefix = [(x, positive.clone()), (y, negative.clone())];
        assert!(roots(&polynomial, &z, &prefix, limits).unwrap().is_empty());
        assert_eq!(
            sign(&p(Expr::add([v("x"), v("y")])), &prefix, limits).unwrap(),
            Ordering::Equal
        );
    }

    #[test]
    fn drops_degree_after_mixed_rational_and_algebraic_substitution() {
        let [r, x, z] = ["r", "x", "z"].map(Symbol::new);
        let limits = NlsatLimits::default();
        let quadratic = p(sub(pow(v("x"), 2), n(2)));
        let positive = roots(&quadratic, &x, &[], limits).unwrap().pop().unwrap();
        let three = RealAlgebraic::from_rational(BigRational::from_integer(3.into())).unwrap();
        let polynomial = p(Expr::add([
            Expr::mul([sub(pow(v("x"), 2), n(2)), pow(v("z"), 2)]),
            sub(v("z"), v("r")),
        ]));
        let actual = roots(
            &polynomial,
            &z,
            &[(r, three.clone()), (x, positive)],
            limits,
        )
        .unwrap();
        assert_eq!(actual.len(), 1);
        assert!(actual[0].equals(&three).unwrap());
    }

    #[test]
    fn isolates_a_four_variable_fiber_with_independent_radicals_and_a_rational() {
        let [r, x, y, z] = ["r", "x", "y", "z"].map(Symbol::new);
        let limits = NlsatLimits::default();
        let radical = |name: &str, radicand| {
            let polynomial = p(sub(pow(v(name), 2), n(radicand)));
            roots(&polynomial, &Symbol::new(name), &[], limits)
                .unwrap()
                .pop()
                .unwrap()
        };
        let rational = RealAlgebraic::from_rational(BigRational::new(1.into(), 3.into())).unwrap();
        let mut prefix = vec![(r, rational), (x, radical("x", 2)), (y, radical("y", 3))];
        let polynomial = p(sub(v("z"), Expr::add([v("r"), v("x"), v("y")])));
        let actual = roots(&polynomial, &z, &prefix, limits).unwrap();
        assert_eq!(actual.len(), 1);
        prefix.push((z, actual.into_iter().next().unwrap()));
        assert_eq!(sign(&polynomial, &prefix, limits).unwrap(), Ordering::Equal);
    }

    #[test]
    fn overlapping_certificates_give_an_exact_rational_sector_or_a_typed_limit() {
        let lower = RealAlgebraic::from_rational(BigRational::zero()).unwrap();
        let upper = RealAlgebraic::from_rational(BigRational::one()).unwrap();
        let sample = sample_between(Some(&lower), Some(&upper), NlsatLimits::default()).unwrap();
        assert_eq!(sample.compare(&lower).unwrap(), Ordering::Greater);
        assert_eq!(sample.compare(&upper).unwrap(), Ordering::Less);
        assert!(rational_value(&sample).is_some());

        let limits = NlsatLimits::default().with_real_algebraic_limits(RealAlgebraicLimits {
            max_refinements: 0,
            ..RealAlgebraicLimits::default()
        });
        assert!(matches!(
            sample_between(Some(&lower), Some(&upper), limits),
            Err(GeometryError::ResourceLimit {
                resource: GeometryResource::Refinements,
                limit: 0
            })
        ));
    }
}
