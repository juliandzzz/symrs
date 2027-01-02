//! Exact univariate sections for NLSAT.

use std::{
    cmp::Ordering,
    collections::{BTreeMap, HashMap},
    rc::Rc,
};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::math::real_geometry::formula::{PolyConstraint, RealFormula, RelationOp};
use symrs::math::real_geometry::{GeometryError, GeometryResource};
use symrs::math::solving::real_algebraic::{
    RealAlgebraic, RealAlgebraicLimits, real_roots_with_limits,
};
use symrs::{Polynomial, Symbol};
use symrs_algebra::{Monomial, resultant_with_limits};

use super::NlsatLimits;
use super::support::{compact_support, primitive};
use symrs_algebra::parametric::sparse::split_variable;

pub(crate) type Roots = Rc<[RealAlgebraic]>;

/// Rational prefix coordinates are substituted into the key polynomial.
/// For a mixed fiber the defining polynomial alone cannot distinguish
/// conjugates; include the exact isolating intervals in variable order.
type Coordinate = (Polynomial, BigRational, BigRational);

fn coordinate(value: &RealAlgebraic) -> Coordinate {
    let interval = value.isolating_interval();
    (
        value.defining_polynomial().clone(),
        interval.lower().clone(),
        interval.upper().clone(),
    )
}

#[derive(Eq, Hash, PartialEq)]
struct Key {
    polynomial: Polynomial,
    axis: Symbol,
    values: Vec<Coordinate>,
}

#[derive(Default)]
pub(crate) struct Cache {
    sections: HashMap<Key, Roots>,
    evaluations: HashMap<(PolyConstraint, Vec<Coordinate>), bool>,
    #[cfg(test)]
    pub(super) hits: usize,
}

impl Cache {
    // Mixed-coordinate evaluations use algebraic separation. Cache only the
    // atom’s own coordinates, and keep the sign-sensitive atom intact.
    pub(super) fn holds(
        &mut self,
        atom: &PolyConstraint,
        assignment: &[(Symbol, RealAlgebraic)],
        limits: NlsatLimits,
    ) -> Result<bool, GeometryError> {
        symrs_core::check_cancelled()?;
        if let Some(sign) = rational_sign(atom.polynomial(), assignment, limits)? {
            return Ok(atom.holds(sign));
        }
        let values = atom
            .polynomial()
            .variables()
            .iter()
            .map(|symbol| {
                let (_, x) = assignment
                    .iter()
                    .find(|(s, _)| s == symbol)
                    .expect("assigned atom");
                coordinate(x)
            })
            .collect();
        let key = (atom.clone(), values);
        if let Some(&answer) = self.evaluations.get(&key) {
            return Ok(answer);
        }
        let answer = RealFormula::Atom(atom.clone()).evaluate(assignment, limits.geometry())?;
        if self.evaluations.len() < limits.max_cells {
            self.evaluations.insert(key, answer);
        }
        Ok(answer)
    }

    /// Distinct roots in ascending order. A nullified fiber makes no cuts.
    pub(crate) fn roots(
        &mut self,
        polynomial: &Polynomial,
        variable: &Symbol,
        prefix: &[(Symbol, RealAlgebraic)],
        limits: NlsatLimits,
    ) -> Result<Roots, GeometryError> {
        symrs_core::check_cancelled()?;
        assert!(!prefix.iter().any(|(symbol, _)| symbol == variable));
        let polynomial = specialize_rationals(polynomial, prefix, limits)?;
        if polynomial.variables().binary_search(variable).is_err() {
            return Ok(Rc::from([]));
        }
        if polynomial.variables().len() == 1 {
            return self.isolate(polynomial, limits);
        }
        let values = polynomial
            .variables()
            .iter()
            .filter(|v| *v != variable)
            .map(|v| {
                let (_, x) = prefix
                    .iter()
                    .find(|(s, _)| s == v)
                    .expect("assigned coefficient variable");
                coordinate(x)
            })
            .collect();
        let key = Key {
            polynomial: polynomial.clone(),
            axis: variable.clone(),
            values,
        };
        if let Some(hit) = self.lookup(&key) {
            return Ok(hit);
        }
        let mut selected = Vec::new();
        if has_positive_degree(&polynomial, variable, prefix, limits)? {
            let eliminant = fiber_eliminant(&polynomial, prefix, limits)?;
            assert_eq!(eliminant.variables(), std::slice::from_ref(variable));
            let mut assignment = prefix.to_vec();
            for candidate in self.isolate(eliminant, limits)?.iter() {
                symrs_core::check_cancelled()?;
                assignment.push((variable.clone(), candidate.clone()));
                let vanishes = vanishes(&polynomial, &assignment, limits)?;
                let (_, candidate) = assignment.pop().expect("candidate was just assigned");
                if vanishes {
                    selected.push(candidate);
                }
            }
        }
        Ok(self.remember(key, selected, limits))
    }

    fn isolate(
        &mut self,
        polynomial: Polynomial,
        limits: NlsatLimits,
    ) -> Result<Roots, GeometryError> {
        let key = Key {
            axis: polynomial.variables()[0].clone(),
            polynomial: primitive(polynomial, limits),
            values: Vec::new(),
        };
        if let Some(hit) = self.lookup(&key) {
            return Ok(hit);
        }
        let mut roots = real_roots_with_limits(&key.polynomial, limits.algebraic)?;
        // All Sturm certificates initially share the same square-free part.
        // Keep its key before reducing individual rational roots to linears.
        let reduced = roots
            .first()
            .map(RealAlgebraic::defining_polynomial)
            .filter(|p| *p != &key.polynomial)
            .map(|p| Key {
                polynomial: primitive(p.clone(), limits),
                axis: key.axis.clone(),
                values: Vec::new(),
            });
        rationalize_quadratic(&mut roots, limits.algebraic);
        let roots = self.remember(key, roots, limits);
        if self.sections.len() < limits.max_cells
            && let Some(reduced) = reduced
        {
            self.sections
                .entry(reduced)
                .or_insert_with(|| Rc::clone(&roots));
        }
        Ok(roots)
    }

    fn lookup(&mut self, key: &Key) -> Option<Roots> {
        let hit = self.sections.get(key)?;
        #[cfg(test)]
        {
            self.hits += 1;
        }
        Some(Rc::clone(hit))
    }

    fn remember(&mut self, key: Key, roots: Vec<RealAlgebraic>, limits: NlsatLimits) -> Roots {
        let roots: Roots = roots.into();
        if self.sections.len() < limits.max_cells {
            self.sections.insert(key, Rc::clone(&roots));
        }
        roots
    }
}

fn rational_sign(
    polynomial: &Polynomial,
    assignment: &[(Symbol, RealAlgebraic)],
    limits: NlsatLimits,
) -> Result<Option<Ordering>, GeometryError> {
    match bounded_rational_sign(polynomial, assignment, limits) {
        Err(GeometryError::ResourceLimit { .. }) => Ok(None),
        result => result,
    }
}

fn bounded_rational_sign(
    polynomial: &Polynomial,
    assignment: &[(Symbol, RealAlgebraic)],
    limits: NlsatLimits,
) -> Result<Option<Ordering>, GeometryError> {
    let variables = polynomial.variables();
    if polynomial.term_count().saturating_mul(variables.len()) >= limits.max_steps {
        return Ok(None);
    }
    let Some(values) = variables
        .iter()
        .map(|variable| {
            let (_, value) = assignment.iter().find(|(symbol, _)| symbol == variable)?;
            rational_value(value)
        })
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(None);
    };
    validate_polynomial(polynomial, limits)?;
    let mut sum = BigRational::zero();
    for (powers, coefficient) in polynomial.terms() {
        symrs_core::check_cancelled()?;
        let mut term = coefficient.clone();
        for (value, &power) in values.iter().zip(powers) {
            if power == 0 {
                continue;
            }
            let bits = value.numer().bits().max(value.denom().bits());
            if bits.saturating_mul(u64::from(power)) > limits.algebraic.max_coefficient_bits {
                return Ok(None);
            }
            if power == 1 {
                term *= value;
            } else {
                term *= bounded_power(value, power, limits)?;
            }
            validate_bits(&term, limits)?;
        }
        sum += term;
        validate_bits(&sum, limits)?;
    }
    Ok(Some(sum.cmp(&BigRational::zero())))
}

pub(super) fn vanishes(
    polynomial: &Polynomial,
    assignment: &[(Symbol, RealAlgebraic)],
    limits: NlsatLimits,
) -> Result<bool, GeometryError> {
    if let Some(sign) = rational_sign(polynomial, assignment, limits)? {
        return Ok(sign.is_eq());
    }
    RealFormula::atom(polynomial.clone(), RelationOp::Eq).evaluate(assignment, limits.geometry())
}

pub(super) fn specialize_rationals(
    polynomial: &Polynomial,
    prefix: &[(Symbol, RealAlgebraic)],
    limits: NlsatLimits,
) -> Result<Polynomial, GeometryError> {
    validate_polynomial(polynomial, limits)?;
    let variables = polynomial.variables();
    let rationals: Vec<_> = variables
        .iter()
        .enumerate()
        .filter_map(|(i, symbol)| {
            let (_, value) = prefix.iter().find(|(assigned, _)| assigned == symbol)?;
            rational_value(value).map(|value| (i, value))
        })
        .collect();
    if rationals.is_empty() {
        // `variables()` can contain unused ambient variables after cancellation.
        return Ok(compact_support(polynomial.clone()));
    }
    let mut terms = BTreeMap::<_, BigRational>::new();
    for (powers, coefficient) in polynomial.terms() {
        symrs_core::check_cancelled()?;
        let mut powers = powers.to_vec();
        let mut value = coefficient.clone();
        for (i, rational) in &rationals {
            value *= bounded_power(rational, powers[*i], limits)?;
            validate_bits(&value, limits)?;
            powers[*i] = 0;
        }
        let coefficient = terms
            .entry(Monomial(powers.into_boxed_slice()))
            .or_default();
        *coefficient += value;
        validate_bits(coefficient, limits)?;
    }
    terms.retain(|_, value| !value.is_zero());
    Ok(compact_support(Polynomial {
        variables: variables.to_vec(),
        terms,
    }))
}

fn has_positive_degree(
    polynomial: &Polynomial,
    variable: &Symbol,
    prefix: &[(Symbol, RealAlgebraic)],
    limits: NlsatLimits,
) -> Result<bool, GeometryError> {
    let coefficients = split_variable::<u32>(polynomial, variable)?;
    for (_, coefficient) in coefficients.range(1..).rev() {
        symrs_core::check_cancelled()?;
        if !vanishes(coefficient, prefix, limits)? {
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
    let perturbation = Polynomial {
        variables: vec![probe.clone()],
        terms: BTreeMap::from([(Monomial(Box::new([1])), BigRational::one())]),
    };
    let mut norm = polynomial + perturbation;
    for (symbol, value) in prefix {
        symrs_core::check_cancelled()?;
        if norm.variables().binary_search(symbol).is_err() {
            continue;
        }
        let mut defining = value.defining_polynomial().clone();
        defining.variables[0] = symbol.clone();
        validate_polynomial(&defining, limits)?;
        norm = resultant_with_limits(&defining, &norm, symbol, &limits.elimination)
            .map_err(GeometryError::Elimination)?;
        validate_polynomial(&norm, limits)?;
    }

    // The iterated resultant is, up to scale, the product of (probe + fiber)
    // over all conjugate tuples. The lowest probe coefficient drops exactly
    // the identically-zero conjugate fibers; candidates still need filtering.
    let (_, eliminant) = split_variable::<u32>(&norm, &probe)?
        .pop_first()
        .expect("nonzero perturbed norm");
    Ok(compact_support(eliminant))
}

/// Rational sections of a reducible quadratic otherwise carry quadratic
/// certificates into every later fiber. Only replace a root after exact
/// discriminant and isolating-interval checks.
fn rationalize_quadratic(roots: &mut [RealAlgebraic], limits: RealAlgebraicLimits) {
    let Some(first) = roots.first() else {
        return;
    };
    let mut coefficients = [
        BigRational::zero(),
        BigRational::zero(),
        BigRational::zero(),
    ];
    for (powers, value) in first.defining_polynomial().terms() {
        let bits = value.numer().bits().max(value.denom().bits());
        if powers[0] > 2 || bits.saturating_mul(8).saturating_add(8) > limits.max_coefficient_bits {
            return;
        }
        coefficients[powers[0] as usize] = value.clone();
    }
    let [c, b, a] = coefficients;
    if a.is_zero() {
        return;
    }
    let discriminant = &b * &b - &a * c * BigInt::from(4);
    if discriminant.is_negative() {
        return;
    }
    let sqrt = BigRational::new(discriminant.numer().sqrt(), discriminant.denom().sqrt());
    if &sqrt * &sqrt == discriminant {
        let denominator = a * BigInt::from(2);
        let candidates = [(-&b - &sqrt) / &denominator, (-&b + &sqrt) / denominator];
        // A new linear certificate can overlap the other original interval.
        // Match each original section once, before replacing that certificate.
        for root in roots {
            if let Some(value) = candidates
                .iter()
                .find(|r| root.isolating_interval().contains(r))
                && let Ok(linear) = RealAlgebraic::from_rational_with_limits(value.clone(), limits)
            {
                *root = linear;
            }
        }
    }
}

fn rational_value(value: &RealAlgebraic) -> Option<BigRational> {
    value
        .exact_rational()
        .or_else(|| value.is_zero().then(BigRational::zero))
}

fn bounded_power(
    base: &BigRational,
    mut exponent: u32,
    limits: NlsatLimits,
) -> Result<BigRational, GeometryError> {
    let mut result = BigRational::one();
    let mut factor = base.clone();
    while exponent != 0 {
        symrs_core::check_cancelled()?;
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

fn validate_polynomial(polynomial: &Polynomial, limits: NlsatLimits) -> Result<(), GeometryError> {
    let terms = limits.elimination.max_intermediate_terms;
    if polynomial.term_count() > terms {
        return Err(exceeded(GeometryResource::Terms, terms as u64));
    }
    let degree = limits.algebraic.max_degree;
    for (powers, coefficient) in polynomial.terms() {
        symrs_core::check_cancelled()?;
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
    use symrs::Expr;
    fn roots(
        p: &Polynomial,
        variable: &Symbol,
        prefix: &[(Symbol, RealAlgebraic)],
        limits: NlsatLimits,
    ) -> Result<Vec<RealAlgebraic>, GeometryError> {
        Ok(Cache::default()
            .roots(p, variable, prefix, limits)?
            .to_vec())
    }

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
        assert!(vanishes(&p(Expr::add([v("x"), v("y")])), &prefix, limits).unwrap());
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
        assert!(vanishes(&polynomial, &prefix, limits).unwrap());
    }

    #[test]
    fn rational_quadratic_sections_stay_small() {
        let x = Symbol::new("x");
        let polynomial = p(sub(pow(v("x"), 2), n(4)));
        let limits = NlsatLimits::default();
        let cuts = roots(&polynomial, &x, &[], limits).unwrap();
        assert_eq!(cuts.len(), 2);
        for (cut, value) in cuts.iter().zip([-2, 2]) {
            assert_eq!(
                cut.exact_rational(),
                Some(BigRational::from_integer(value.into()))
            );
        }
        let half = BigRational::new(1.into(), 2.into());
        let close = p(Expr::mul([v("x"), sub(Expr::mul([n(2), v("x")]), n(1))]));
        let cuts = roots(&close, &x, &[], limits).unwrap();
        assert_eq!(cuts.len(), 2);
        assert_eq!(cuts[0].exact_rational(), Some(BigRational::zero()));
        assert_eq!(cuts[1].exact_rational(), Some(half));
    }

    #[test]
    fn cache_shares_square_free_isolations_but_distinguishes_conjugates() {
        let limits = NlsatLimits::default();
        let mut cache = Cache::default();
        let [x, y] = ["x", "y"].map(Symbol::new);
        let quadratic = sub(pow(v("x"), 2), n(2));
        let repeated = p(pow(quadratic.clone(), 2));
        let original = cache.roots(&repeated, &x, &[], limits).unwrap();
        let scaled = p(Expr::mul([n(-3), quadratic]));
        let roots = cache.roots(&scaled, &x, &[], limits).unwrap();
        assert!(Rc::ptr_eq(&original, &roots));
        let fiber = p(sub(v("y"), v("x")));
        for i in [0, 1, 0] {
            let prefix = [(x.clone(), roots[i].clone())];
            let selected = cache.roots(&fiber, &y, &prefix, limits).unwrap();
            assert_eq!(selected.len(), 1);
            assert!(selected[0].equals(&roots[i]).unwrap());
        }
    }
}
