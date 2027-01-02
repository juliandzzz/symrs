//! Canonical nonzero restrictions for exact products and Laurent sums.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use super::{AtomKind, Expr, Inline};

impl Expr {
    pub(super) fn primitive_nonzero_sum(
        &self,
        terms: &[Expr],
        mut require: impl FnMut(Expr),
    ) -> Option<Expr> {
        // An integer constant precludes a common monomial, and the other
        // term has unit coefficient and no negative power.
        if let [constant, term] = terms
            && constant
                .as_rational()
                .is_some_and(|r| r.is_integer() && !r.is_zero())
            && term.as_rational().is_none()
            && term.simple_summand()
        {
            return Some(self.clone());
        }
        let mut monomials: Vec<_> = terms.iter().map(Self::guard_monomial).collect();
        monomials.retain(|term| !term.coefficient.is_zero());
        let common = Monomial::common_powers(&monomials);
        for (base, exponent) in common {
            require(base.clone());
            for term in &mut monomials {
                *term.powers.entry(base).or_default() -= &exponent;
            }
        }

        let mut coefficients = BTreeMap::new();
        for term in monomials {
            let (factor, base) = Self::monomial_base(term.powers);
            Self::accumulate(&mut coefficients, base, term.coefficient * factor);
        }
        coefficients.retain(|_, coefficient| !coefficient.is_zero());
        if coefficients.len() < 2 {
            require(
                coefficients
                    .into_keys()
                    .next()
                    .unwrap_or_else(|| Expr::integer(0)),
            );
            return None;
        }

        // Order coefficient-free monomials: changing the sign can reorder scaled terms.
        let content = Self::signed_content(&coefficients);
        let primitive = coefficients
            .into_iter()
            .map(|(base, coefficient)| {
                let coefficient = coefficient / &content;
                if base.is_one() {
                    Expr::from_normalized_rational(coefficient)
                } else {
                    Expr::scale_canonical_base(coefficient, base)
                }
            })
            .collect::<Vec<_>>();
        if primitive
            .iter()
            .any(|term| term.atom_kind() == AtomKind::Add)
        {
            // Removing a common factor or coefficient can expose a nested sum.
            require(Expr::add(primitive).without_conditions());
            return None;
        }
        Some(Expr::finish_commutative(
            primitive,
            Vec::new(),
            0,
            Inline::Add,
        ))
    }

    fn monomial_base(powers: BTreeMap<&Expr, BigInt>) -> (BigRational, Expr) {
        let factors = powers
            .into_iter()
            .filter_map(|(base, exponent)| {
                if exponent.is_zero() {
                    None
                } else if exponent.is_one() {
                    Some(base.clone())
                } else {
                    Some(Expr::power_node(base.clone(), exponent))
                }
            })
            .collect::<Vec<_>>();
        // Clearing (a*b)^-1 can expose a product with its own coefficient.
        if factors
            .iter()
            .any(|factor| matches!(factor.atom_kind(), AtomKind::Mul | AtomKind::Num))
        {
            let term = Self::mul(factors).without_conditions();
            if let Some(value) = term.as_rational() {
                return (value.clone(), Self::integer(1));
            }
            return Self::coefficient_and_base(term);
        }
        (
            BigRational::one(),
            Self::finish_commutative(factors, Vec::new(), 1, Inline::Mul),
        )
    }

    fn signed_content(coefficients: &BTreeMap<Expr, BigRational>) -> BigRational {
        let mut numerator = BigInt::zero();
        let mut denominator = BigInt::one();
        for coefficient in coefficients.values() {
            numerator = numerator.gcd(coefficient.numer());
            denominator = denominator.lcm(coefficient.denom());
        }
        if coefficients
            .iter()
            .find(|(base, _)| !base.is_one())
            .is_some_and(|(_, c)| c.is_negative())
        {
            numerator = -numerator;
        }
        BigRational::new(numerator, denominator)
    }
}

pub(super) struct Monomial<T> {
    pub(super) coefficient: BigRational,
    pub(super) powers: BTreeMap<T, BigInt>,
}

impl<T: Ord + Copy> Monomial<T> {
    fn common_powers(terms: &[Self]) -> Vec<(T, BigInt)> {
        let mut minima = BTreeMap::new();
        for term in terms {
            for (&base, exponent) in &term.powers {
                let (minimum, count) = minima.entry(base).or_insert((exponent, 0));
                *minimum = (*minimum).min(exponent);
                *count += 1;
            }
        }
        // Missing factors have exponent zero, so only denominators survive gaps.
        minima
            .into_iter()
            .filter(|(_, (minimum, count))| {
                minimum.is_negative() || (*count == terms.len() && minimum.is_positive())
            })
            .map(|(base, (minimum, _))| (base, minimum.clone()))
            .collect()
    }
}
