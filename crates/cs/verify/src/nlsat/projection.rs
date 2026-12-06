//! Model-based, single-step projection of a fiber conflict.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};

use num_rational::BigRational;
use symrs::math::RealAlgebraic;
use symrs::math::real_geometry::GeometryError;
use symrs::{Polynomial, Symbol};
use symrs_algebra::elimination::{
    EliminationError, EliminationResource, discriminant_with_limits, resultant_with_limits,
};
use symrs_algebra::polynomial::Monomial;

use super::{NlsatLimits, fiber};

/// On a connected lower cell containing `prefix`, sign invariance of the
/// returned polynomials preserves the simultaneous root order and signs of
/// `support` on its stack. Support uses only `variable` and earlier variables.
pub(super) fn project(
    support: &[Polynomial],
    variable: &Symbol,
    prefix: &[(Symbol, RealAlgebraic)],
    limits: NlsatLimits,
) -> Result<Vec<Polynomial>, GeometryError> {
    let mut lower = Projection::new(variable, prefix, limits);
    let mut active = Vec::new();
    for polynomial in support {
        if let Some(current) = lower.specialize(polynomial)? {
            lower.fix_root_multiplicities(&current)?;
            for other in &active {
                lower.fix_root_intersections(&current, other)?;
            }
            active.push(current);
        }
    }
    Ok(lower.finish())
}

struct FiberPolynomial {
    polynomial: Polynomial,
    coefficients: Coefficients,
    degree: u32,
}

struct Projection<'a> {
    variable: &'a Symbol,
    prefix: &'a [(Symbol, RealAlgebraic)],
    limits: NlsatLimits,
    polynomials: HashMap<Polynomial, (usize, Option<bool>)>,
}

impl<'a> Projection<'a> {
    fn new(
        variable: &'a Symbol,
        prefix: &'a [(Symbol, RealAlgebraic)],
        limits: NlsatLimits,
    ) -> Self {
        Self {
            variable,
            prefix,
            limits,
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
        let mut coefficients = coefficients_in(polynomial, axis);
        let Some(degree) = self.fix_degree(&mut coefficients)? else {
            // Every coefficient vanishes throughout the lower cell.
            return Ok(None);
        };
        if degree == 0 {
            return Ok(None);
        }
        let mut truncated = polynomial.clone();
        truncated
            .terms
            .retain(|monomial, _| monomial.0[axis] <= degree);
        Ok(Some(FiberPolynomial {
            polynomial: compact_support(truncated),
            coefficients,
            degree,
        }))
    }

    fn fix_root_multiplicities(&mut self, fiber: &FiberPolynomial) -> Result<(), GeometryError> {
        if fiber.degree == 1 || fiber.polynomial.variables().len() == 1 {
            return Ok(());
        }
        let discriminant =
            discriminant_with_limits(&fiber.polynomial, self.variable, &self.limits.elimination)?;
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
            self.fix_gcd_degree(fiber.coefficients.clone(), derivative)?;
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
        if current.polynomial == other.polynomial || both_fixed {
            return Ok(());
        }
        let resultant = resultant_with_limits(
            &current.polynomial,
            &other.polynomial,
            self.variable,
            &self.limits.elimination,
        )?;
        if current.degree.min(other.degree) == 1 {
            self.retain(resultant);
        } else if !self.fix_nonzero(resultant)? {
            let (left, right) = if current.degree >= other.degree {
                (current, other)
            } else {
                (other, current)
            };
            self.fix_gcd_degree(left.coefficients.clone(), right.coefficients.clone())?;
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
            let mut remainder = pseudo_remainder(left, &right, term_limit)?;
            // Pin the specialized Euclidean degree, including a zero remainder.
            // Every divisor pivot is thereby nonzero throughout the lower cell.
            if self.fix_degree(&mut remainder)?.unwrap_or(0) == 0 {
                return Ok(());
            }
            left = right;
            right = remainder;
        }
    }

    fn fix_degree(
        &mut self,
        coefficients: &mut Coefficients,
    ) -> Result<Option<u32>, GeometryError> {
        while let Some((&degree, coefficient)) = coefficients.last_key_value() {
            if self.fix_nonzero(coefficient.clone())? {
                return Ok(Some(degree));
            }
            coefficients.pop_last();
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
        let nonzero = fiber::sign(&polynomial, self.prefix, self.limits)? != Ordering::Equal;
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

type Coefficients = BTreeMap<u32, Polynomial>;

fn pseudo_remainder(
    mut dividend: Coefficients,
    divisor: &Coefficients,
    term_limit: usize,
) -> Result<Coefficients, GeometryError> {
    let (&divisor_degree, divisor_lead) = divisor.last_key_value().expect("nonzero divisor");
    let tail_terms = divisor
        .range(..divisor_degree)
        .map(|(_, p)| p.term_count())
        .sum::<usize>();
    while let Some((&degree, _)) = dividend.last_key_value() {
        if degree < divisor_degree {
            break;
        }
        // The two leading terms cancel in lc(divisor) * dividend
        // - lc(dividend) * x^(degree - divisor_degree) * divisor.
        let (_, lead) = dividend.pop_last().expect("nonzero dividend");
        let dividend_terms = dividend.values().map(Polynomial::term_count).sum::<usize>();
        let bound = dividend_terms
            .saturating_mul(divisor_lead.term_count())
            .saturating_add(tail_terms.saturating_mul(lead.term_count()));
        if bound > term_limit {
            return Err(EliminationError::ResourceLimit {
                resource: EliminationResource::IntermediateTerms,
                limit: term_limit,
            }
            .into());
        }
        for coefficient in dividend.values_mut() {
            *coefficient = divisor_lead.mul(coefficient)?;
        }
        let shift = degree - divisor_degree;
        for (&power, coefficient) in divisor.range(..divisor_degree) {
            let product = lead.mul(coefficient)?;
            let power = power + shift;
            let sum = match dividend.remove(&power) {
                Some(previous) => previous - product,
                None => -product,
            };
            if !sum.is_zero() {
                dividend.insert(power, sum);
            }
        }
    }
    Ok(dividend)
}

fn coefficients_in(polynomial: &Polynomial, axis: usize) -> Coefficients {
    let mut variables = polynomial.variables().to_vec();
    variables.remove(axis);
    let mut coefficients = BTreeMap::new();
    for (powers, scalar) in polynomial.terms() {
        let mut powers = powers.to_vec();
        let degree = powers.remove(axis);
        let coefficient = coefficients.entry(degree).or_insert_with(|| Polynomial {
            variables: variables.clone(),
            terms: BTreeMap::new(),
        });
        coefficient
            .terms
            .insert(Monomial(powers.into_boxed_slice()), scalar.clone());
    }
    coefficients
}

fn compact_support(polynomial: Polynomial) -> Polynomial {
    let used: Vec<_> = (0..polynomial.variables().len())
        .filter(|&axis| polynomial.terms().any(|(powers, _)| powers[axis] != 0))
        .collect();
    if used.len() == polynomial.variables().len() {
        return polynomial;
    }
    let variables = used
        .iter()
        .map(|&axis| polynomial.variables()[axis].clone())
        .collect();
    let terms = polynomial
        .terms
        .into_iter()
        .map(|(monomial, scalar)| {
            let powers = used.iter().map(|&axis| monomial.0[axis]).collect();
            (Monomial(powers), scalar)
        })
        .collect();
    Polynomial { variables, terms }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{n, p, pow, sub, v};
    use symrs::Expr;
    use symrs::math::solving::real_algebraic::real_roots;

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
        let projected = project(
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
        let projected = project(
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
        let projected = project(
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
        let projected = project(&[polynomial], &Symbol::new("y"), &at_collision, limits).unwrap();

        assert!(projected.iter().any(|q| {
            fiber::sign(q, &at_collision, limits).unwrap() == Ordering::Equal
                && fiber::sign(q, &off_collision, limits).unwrap() != Ordering::Equal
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
        let projected = project(&[p1, p2], &Symbol::new("y"), &at_collision, limits).unwrap();

        assert!(projected.iter().any(|q| {
            fiber::sign(q, &at_collision, limits).unwrap() == Ordering::Equal
                && fiber::sign(q, &off_collision, limits).unwrap() != Ordering::Equal
        }));
    }

    #[test]
    fn degenerate_rank_certificate_respects_sparse_intermediate_limits() {
        let y = Symbol::new("y");
        let dividend = p(Expr::add([pow(v("y"), 2), v("a")]));
        let divisor = p(Expr::add([v("y"), v("a")]));
        let dividend = coefficients_in(&dividend, dividend.variables().binary_search(&y).unwrap());
        let divisor = coefficients_in(&divisor, divisor.variables().binary_search(&y).unwrap());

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
