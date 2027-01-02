//! Model-based, single-step projection of a fiber conflict.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use num_rational::BigRational;
use symrs::math::RealAlgebraic;
use symrs::math::real_geometry::GeometryError;
use symrs::{Polynomial, Symbol};
use symrs_algebra::elimination::{
    EliminationError, EliminationResource, discriminant_with_limits, resultant_with_limits,
};

use super::support::{Coefficients, compact_support};
use super::{NlsatLimits, fiber};
use symrs_algebra::parametric::sparse::{
    self, PseudoRemainderError, PseudoRemainderWork, split_variable,
};

/// Algebraic elimination depends on the truncated polynomial and axis, not
/// the prefix that selected the degree. Sign and gcd tests stay prefix-local.
#[derive(Default)]
pub(crate) struct Cache {
    ids: HashMap<(Symbol, Polynomial), usize>,
    coefficients: HashMap<usize, Rc<Coefficients>>,
    #[cfg(test)]
    pub(super) hits: usize,
    results: HashMap<(usize, usize), Polynomial>,
}

impl Cache {
    /// On a connected lower cell containing `prefix`, sign invariance of the
    /// returned polynomials preserves the simultaneous root order and signs of
    /// `support` on its stack. Support uses only `variable` and earlier variables.
    pub(crate) fn project(
        &mut self,
        support: &[Polynomial],
        variable: &Symbol,
        prefix: &[(Symbol, RealAlgebraic)],
        limits: NlsatLimits,
    ) -> Result<Vec<Polynomial>, GeometryError> {
        // IDs must stay stable until the whole current projection is done.
        if self.ids.len() >= limits.max_cells || self.results.len() >= limits.max_cells {
            *self = Self::default();
        }
        let mut seen = HashSet::new();
        let mut lower = Projection::new(variable, prefix, limits, self);
        let mut active = Vec::new();
        for polynomial in support {
            symrs_core::check_cancelled()?;
            if let Some(current) = lower.specialize(polynomial)?
                && seen.insert(current.id)
            {
                lower.fix_root_multiplicities(&current)?;
                for other in &active {
                    symrs_core::check_cancelled()?;
                    lower.fix_root_intersections(&current, other)?;
                }
                active.push(current);
            }
        }
        Ok(lower.finish())
    }

    fn id(&mut self, axis: &Symbol, polynomial: &Polynomial) -> usize {
        let next = self.ids.len();
        *self
            .ids
            .entry((axis.clone(), polynomial.clone()))
            .or_insert(next)
    }

    /// Diagonal entries store discriminants. Off-diagonal entries are used
    /// only up to sign, so reversing a resultant shares its entry.
    fn eliminate(
        &mut self,
        i: usize,
        j: usize,
        compute: impl FnOnce() -> Result<Polynomial, EliminationError>,
    ) -> Result<Polynomial, GeometryError> {
        use std::collections::hash_map::Entry;
        match self.results.entry((i.min(j), i.max(j))) {
            Entry::Occupied(entry) => {
                #[cfg(test)]
                {
                    self.hits += 1;
                }
                Ok(entry.get().clone())
            }
            Entry::Vacant(entry) => Ok(entry.insert(compute()?).clone()),
        }
    }
}

struct FiberPolynomial {
    id: usize,
    polynomial: Polynomial,
    coefficients: Rc<Coefficients>,
    degree: u32,
}

struct Projection<'a> {
    variable: &'a Symbol,
    prefix: &'a [(Symbol, RealAlgebraic)],
    limits: NlsatLimits,
    cache: &'a mut Cache,
    polynomials: HashMap<Polynomial, (usize, Option<bool>)>,
}

impl<'a> Projection<'a> {
    fn new(
        variable: &'a Symbol,
        prefix: &'a [(Symbol, RealAlgebraic)],
        limits: NlsatLimits,
        cache: &'a mut Cache,
    ) -> Self {
        Self {
            variable,
            prefix,
            limits,
            cache,
            polynomials: HashMap::new(),
        }
    }

    fn specialize(
        &mut self,
        polynomial: &Polynomial,
    ) -> Result<Option<FiberPolynomial>, GeometryError> {
        let Ok(axis) = polynomial.variables().binary_search(self.variable) else {
            self.retain(polynomial.clone());
            return Ok(None);
        };
        let id = self.cache.id(self.variable, polynomial);
        let mut coefficients = match self.cache.coefficients.entry(id) {
            std::collections::hash_map::Entry::Occupied(entry) => Rc::clone(entry.get()),
            std::collections::hash_map::Entry::Vacant(entry) => {
                Rc::clone(entry.insert(Rc::new(split_variable(polynomial, self.variable)?)))
            }
        };
        let Some(degree) = self.fix_degree(&coefficients)? else {
            // Every coefficient vanishes throughout the lower cell.
            return Ok(None);
        };
        if degree == 0 {
            return Ok(None);
        }
        let (id, polynomial) = if coefficients
            .last_key_value()
            .is_some_and(|(&top, _)| top == degree)
        {
            (id, polynomial.clone())
        } else {
            Rc::make_mut(&mut coefficients).retain(|&power, _| power <= degree);
            let mut truncated = polynomial.clone();
            truncated
                .terms
                .retain(|monomial, _| monomial.0[axis] <= degree);
            let truncated = compact_support(truncated);
            (self.cache.id(self.variable, &truncated), truncated)
        };
        Ok(Some(FiberPolynomial {
            id,
            polynomial,
            coefficients,
            degree,
        }))
    }

    fn fix_root_multiplicities(&mut self, fiber: &FiberPolynomial) -> Result<(), GeometryError> {
        if fiber.degree == 1 || fiber.polynomial.variables().len() == 1 {
            return Ok(());
        }
        let discriminant = self.cache.eliminate(fiber.id, fiber.id, || {
            discriminant_with_limits(&fiber.polynomial, self.variable, &self.limits.elimination)
        })?;
        if fiber.degree == 2 {
            self.retain(discriminant);
        } else if !self.fix_nonzero(discriminant)? {
            let derivative = fiber
                .coefficients
                .range(1..)
                .map(|(&degree, coefficient)| {
                    let scalar = BigRational::from_integer(degree.into());
                    let mut coefficient = coefficient.clone();
                    for value in coefficient.terms.values_mut() {
                        *value *= &scalar;
                    }
                    (degree - 1, coefficient)
                })
                .collect();
            self.fix_gcd_degree((*fiber.coefficients).clone(), derivative)?;
        }
        Ok(())
    }

    fn fix_root_intersections(
        &mut self,
        current: &FiberPolynomial,
        other: &FiberPolynomial,
    ) -> Result<(), GeometryError> {
        let both_fixed =
            current.polynomial.variables().len() == 1 && other.polynomial.variables().len() == 1;
        if current.id == other.id || both_fixed {
            return Ok(());
        }
        let resultant = self.cache.eliminate(current.id, other.id, || {
            resultant_with_limits(
                &current.polynomial,
                &other.polynomial,
                self.variable,
                &self.limits.elimination,
            )
        })?;
        if current.degree.min(other.degree) == 1 {
            self.retain(resultant);
        } else if !self.fix_nonzero(resultant)? {
            let (left, right) = if current.degree >= other.degree {
                (current, other)
            } else {
                (other, current)
            };
            self.fix_gcd_degree((*left.coefficients).clone(), (*right.coefficients).clone())?;
        }
        Ok(())
    }

    /// Constant gcd degree with the derivative fixes the number of distinct
    /// complex roots, so each local root cluster has fixed multiplicity.
    /// Constant pairwise gcd degree then prevents shared clusters from splitting:
    /// locally no other clusters can merge to compensate for the lost gcd degree.
    fn fix_gcd_degree(
        &mut self,
        mut left: Coefficients,
        mut right: Coefficients,
    ) -> Result<(), GeometryError> {
        let term_limit = self.limits.elimination.max_intermediate_terms;
        loop {
            symrs_core::check_cancelled()?;
            let mut remainder = pseudo_remainder(left, &right, term_limit)?;
            // Pin the specialized Euclidean degree, including a zero remainder.
            // Every divisor pivot is thereby nonzero throughout the lower cell.
            let degree = self.fix_degree(&remainder)?.unwrap_or(0);
            if degree == 0 {
                return Ok(());
            }
            remainder.retain(|&power, _| power <= degree);
            left = right;
            right = remainder;
        }
    }

    fn fix_degree(&mut self, coefficients: &Coefficients) -> Result<Option<u32>, GeometryError> {
        for (&degree, coefficient) in coefficients.iter().rev() {
            symrs_core::check_cancelled()?;
            if self.fix_nonzero(coefficient.clone())? {
                return Ok(Some(degree));
            }
        }
        Ok(None)
    }

    fn fix_nonzero(&mut self, polynomial: Polynomial) -> Result<bool, GeometryError> {
        let polynomial = compact_support(polynomial);
        if polynomial.variables().is_empty() {
            return Ok(!polynomial.is_zero());
        }
        if let Some((_, Some(nonzero))) = self.polynomials.get(&polynomial) {
            return Ok(*nonzero);
        }
        let nonzero = !fiber::vanishes(&polynomial, self.prefix, self.limits)?;
        let index = self.polynomials.len();
        self.polynomials
            .entry(polynomial)
            .or_insert((index, None))
            .1 = Some(nonzero);
        Ok(nonzero)
    }

    fn retain(&mut self, polynomial: Polynomial) {
        let polynomial = compact_support(polynomial);
        if !polynomial.variables().is_empty() {
            let index = self.polynomials.len();
            self.polynomials.entry(polynomial).or_insert((index, None));
        }
    }

    fn finish(self) -> Vec<Polynomial> {
        let mut ordered: Vec<_> = self.polynomials.into_iter().collect();
        ordered.sort_unstable_by_key(|(_, (index, _))| *index);
        ordered
            .into_iter()
            .map(|(polynomial, _)| polynomial)
            .collect()
    }
}

fn pseudo_remainder(
    dividend: Coefficients,
    divisor: &Coefficients,
    term_limit: usize,
) -> Result<Coefficients, GeometryError> {
    let limit = || EliminationError::ResourceLimit {
        resource: EliminationResource::IntermediateTerms,
        limit: term_limit,
    };
    sparse::pseudo_remainder(dividend, divisor, |event| match event {
        PseudoRemainderWork::Step { term_bound } if term_bound > term_limit => Err(limit()),
        _ => Ok(()),
    })
    .map_err(|error| match error {
        PseudoRemainderError::Meter(error) => error.into(),
        PseudoRemainderError::TermCountOverflow => limit().into(),
        PseudoRemainderError::Cancelled(error) => error.into(),
        PseudoRemainderError::Polynomial(error) => error.into(),
        PseudoRemainderError::ZeroDivisor => GeometryError::ZeroPolynomial,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{n, p, pow, sub, v};
    use symrs::Expr;
    use symrs::math::solving::real_algebraic::real_roots;

    #[test]
    fn cache_shares_reversed_pairs_but_separates_degree_drops() {
        let mut cache = Cache::default();
        let limits = NlsatLimits::default();
        let y = Symbol::new("y");
        let q = p(Expr::add([
            Expr::mul([v("a"), pow(v("y"), 2)]),
            v("y"),
            v("b"),
        ]));
        let l = p(sub(v("y"), n(1)));
        let regular = rational_prefix([("a", 1), ("b", 0)]);
        let dropped = rational_prefix([("a", 0), ("b", 0)]);
        let expected = cache
            .project(&[q.clone(), l.clone()], &y, &regular, limits)
            .unwrap();
        assert_eq!(cache.results.len(), 2);
        let reversed = cache
            .project(&[l.clone(), q.clone()], &y, &regular, limits)
            .unwrap();
        assert_eq!(expected, reversed);
        assert_eq!(cache.results.len(), 2);
        let result = cache.project(&[q, l], &y, &dropped, limits).unwrap();
        assert_eq!(cache.results.len(), 3);
        let collision = rational_prefix([("a", 0), ("b", -1)]);
        assert!(result.iter().any(|r| {
            !fiber::vanishes(r, &dropped, limits).unwrap()
                && fiber::vanishes(r, &collision, limits).unwrap()
        }));
    }

    #[test]
    fn regular_projection_preserves_lower_support_leading_sign_and_root_order() {
        let [a, b, y] = [v("a"), v("b"), v("y")];
        let quadratic = p(Expr::add([
            Expr::mul([b.clone(), pow(y.clone(), 2)]),
            y.clone(),
            a.clone(),
        ]));
        let linear = p(sub(y, n(1)));
        let lower = p(Expr::add([a.clone(), b.clone()]));
        let projected = Cache::default()
            .project(
                &[quadratic, linear, lower.clone()],
                &Symbol::new("y"),
                &rational_prefix([("a", 0), ("b", 1)]),
                NlsatLimits::default(),
            )
            .unwrap();

        assert_eq!(
            projected,
            [
                p(b.clone()),
                p(sub(n(1), Expr::mul([n(4), a.clone(), b.clone()]))),
                p(Expr::add([a, b, n(1)])),
                lower,
            ]
        );
    }

    #[test]
    fn degree_zero_and_nullification_pin_exactly_the_leading_chain() {
        let [a, b, y] = [v("a"), v("b"), v("y")];
        let variable_part = Expr::add([
            Expr::mul([b.clone(), pow(y.clone(), 3)]),
            Expr::mul([a.clone(), y]),
        ]);
        let limits = NlsatLimits::default().with_elimination_limits(
            symrs_algebra::elimination::EliminationLimits {
                max_sylvester_dimension: 0,
                ..Default::default()
            },
        );
        let projected = Cache::default()
            .project(
                &[
                    p(Expr::add([variable_part.clone(), n(2)])),
                    p(variable_part),
                ],
                &Symbol::new("y"),
                &rational_prefix([("a", 0), ("b", 0)]),
                limits,
            )
            .unwrap();

        assert_eq!(projected, [p(b), p(a)]);
    }

    #[test]
    fn algebraic_degree_drop_uses_the_specialized_discriminant() {
        let [a, b, y] = [v("a"), v("b"), v("y")];
        let high_coefficient = sub(pow(a, 2), n(2));
        let positive_root = real_roots(&p(high_coefficient.clone()))
            .unwrap()
            .pop()
            .unwrap();
        let polynomial = p(Expr::add([
            Expr::mul([high_coefficient.clone(), pow(y.clone(), 3)]),
            pow(y, 2),
            Expr::mul([n(-1), b.clone()]),
        ]));
        let projected = Cache::default()
            .project(
                &[polynomial],
                &Symbol::new("y"),
                &[
                    (Symbol::new("a"), positive_root),
                    (Symbol::new("b"), rational(0)),
                ],
                NlsatLimits::default(),
            )
            .unwrap();

        assert_eq!(projected, [p(high_coefficient), p(Expr::mul([n(4), b]))]);
    }

    #[test]
    fn permanently_repeated_factors_still_detect_changes_in_multiplicity() {
        let [a, y] = [v("a"), v("y")];
        let polynomial = p(Expr::mul([pow(y.clone(), 2), pow(sub(y, a), 2)]));
        let limits = NlsatLimits::default();
        let at_collision = rational_prefix([("a", 0)]);
        let off_collision = rational_prefix([("a", 1)]);
        let projected = Cache::default()
            .project(&[polynomial], &Symbol::new("y"), &at_collision, limits)
            .unwrap();

        assert!(projected.iter().any(|q| {
            fiber::vanishes(q, &at_collision, limits).unwrap()
                && !fiber::vanishes(q, &off_collision, limits).unwrap()
        }));
    }

    #[test]
    fn permanently_shared_root_does_not_hide_an_additional_intersection() {
        let [a, y] = [v("a"), v("y")];
        let p1 = p(Expr::mul([y.clone(), sub(y.clone(), n(1))]));
        let p2 = p(Expr::mul([y.clone(), sub(y, a)]));
        let limits = NlsatLimits::default();
        let at_collision = rational_prefix([("a", 1)]);
        let off_collision = rational_prefix([("a", 2)]);
        let projected = Cache::default()
            .project(&[p1, p2], &Symbol::new("y"), &at_collision, limits)
            .unwrap();

        assert!(projected.iter().any(|q| {
            fiber::vanishes(q, &at_collision, limits).unwrap()
                && !fiber::vanishes(q, &off_collision, limits).unwrap()
        }));
    }

    #[test]
    fn degenerate_rank_certificate_respects_sparse_intermediate_limits() {
        let y = Symbol::new("y");
        let dividend = p(Expr::add([pow(v("y"), 2), v("a")]));
        let divisor = p(Expr::add([v("y"), v("a")]));
        let dividend = split_variable(&dividend, &y).unwrap();
        let divisor = split_variable(&divisor, &y).unwrap();

        assert!(matches!(
            pseudo_remainder(dividend, &divisor, 1),
            Err(GeometryError::Elimination(
                EliminationError::ResourceLimit {
                    resource: EliminationResource::IntermediateTerms,
                    limit: 1,
                }
            ))
        ));
    }

    fn rational_prefix<const N: usize>(entries: [(&str, i64); N]) -> [(Symbol, RealAlgebraic); N] {
        entries.map(|(name, value)| (Symbol::new(name), rational(value)))
    }

    fn rational(value: i64) -> RealAlgebraic {
        RealAlgebraic::from_rational(BigRational::from_integer(value.into())).unwrap()
    }
}
