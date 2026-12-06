//! Lexicographic elimination blocks and finite quotient lengths.

use std::collections::BTreeSet;

use num_bigint::BigInt;
use symrs::{Expr, GroebnerBasis, GroebnerLimits, Polynomial, Symbol};

use super::{AlgebraicStatisticsError, Result};

pub(super) struct LexBlocks {
    pub(super) eliminated: Vec<Symbol>,
    pub(super) fiber: Vec<Symbol>,
    pub(super) base: Vec<Symbol>,
}

impl LexBlocks {
    pub(super) fn new(eliminated_count: usize, fiber_count: usize, base_count: usize) -> Self {
        let block = |layer, count| {
            (0..count)
                .map(|index| Symbol::new(format!("@stats:{layer}:{index:020}")))
                .collect()
        };
        Self {
            eliminated: block(0, eliminated_count),
            fiber: block(1, fiber_count),
            base: block(2, base_count),
        }
    }

    pub(super) fn fiber_initial_ideal(&self, basis: &GroebnerBasis) -> FiberInitialIdeal {
        let variables = self
            .eliminated
            .iter()
            .chain(&self.fiber)
            .chain(&self.base)
            .cloned()
            .collect::<Vec<_>>();
        let heads = basis
            .leading_monomials(&variables)
            .expect("lex blocks cover the basis ring");
        let fiber_start = self.eliminated.len();
        let fiber_end = fiber_start + self.fiber.len();
        let mut has_base_relation = false;
        let mut generators = Vec::new();
        for head in heads {
            if head[..fiber_start].iter().any(|&power| power != 0) {
                continue;
            }
            let projected = &head[fiber_start..fiber_end];
            if projected.iter().all(|&power| power == 0) {
                has_base_relation = true;
            } else {
                generators.push(projected.to_vec());
            }
        }
        // Elimination leaves a reduced block-lex basis. All coefficients of its
        // non-base rows are reduced modulo the pure-base basis, so their leading
        // fiber coefficients survive in the fraction field of the base image.
        // Conversely, any relation over that field lifts, after clearing
        // denominators and reducing its coefficients, to a polynomial whose
        // leading term must be divisible by one of these projected heads.
        FiberInitialIdeal {
            variable_count: self.fiber.len(),
            has_base_relation,
            generators,
        }
    }
}

pub(super) struct FiberInitialIdeal {
    variable_count: usize,
    has_base_relation: bool,
    generators: Vec<Vec<u32>>,
}

impl FiberInitialIdeal {
    pub(super) fn is_dominant_over_affine_base(&self) -> bool {
        !self.has_base_relation
    }

    pub(super) fn finite_length(&self, limit: usize) -> Result<Option<usize>> {
        let mut bounded = vec![false; self.variable_count];
        for generator in &self.generators {
            let mut support = generator
                .iter()
                .enumerate()
                .filter(|&(_, &power)| power != 0);
            if let Some((index, _)) = support.next()
                && support.next().is_none()
            {
                bounded[index] = true;
            }
        }
        if !bounded.into_iter().all(|finite| finite) {
            return Ok(None);
        }

        let mut pending = vec![(vec![0; self.variable_count], 0)];
        let mut length = 0;
        while let Some((monomial, start)) = pending.pop() {
            check_limit(length >= limit, "generic fiber standard monomials", limit)?;
            length += 1;
            // Adjoin variables in nondecreasing index order to visit each
            // standard monomial exactly once without a visited set.
            for index in start..self.variable_count {
                let mut next = monomial.clone();
                next[index] += 1;
                if !self
                    .generators
                    .iter()
                    .any(|head| head.iter().zip(&next).all(|(h, n)| h <= n))
                {
                    pending.push((next, index));
                }
            }
        }
        Ok(Some(length))
    }
}

pub(super) fn variable(symbol: &Symbol) -> Result<Polynomial> {
    Ok(Polynomial::from_expr(&Expr::from(symbol))?)
}

pub(super) fn monomial(powers: impl IntoIterator<Item = (Symbol, u32)>) -> Result<Polynomial> {
    Ok(Polynomial::from_expr(&term(powers))?)
}

pub(super) fn rename(
    polynomial: &Polynomial,
    from: &[Symbol],
    to: &[Symbol],
) -> Result<Polynomial> {
    let symbols = polynomial
        .variables()
        .iter()
        .map(|symbol| {
            from.iter()
                .position(|old| old == symbol)
                .map(|index| &to[index])
                .expect("renaming map covers declared variables")
        })
        .collect::<Vec<_>>();
    let expression = Expr::add(polynomial.terms().map(|(exponents, coefficient)| {
        let powers = symbols.iter().copied().zip(exponents.iter().copied());
        Expr::from(coefficient.clone()) * term(powers)
    }));
    Ok(Polynomial::from_expr(&expression)?)
}

pub(super) fn derivative(polynomial: &Polynomial, symbol: &Symbol) -> Result<Polynomial> {
    let Ok(column) = polynomial.variables().binary_search(symbol) else {
        return Ok(Polynomial::zero());
    };
    let expression = Expr::add(polynomial.terms().filter_map(|(exponents, coefficient)| {
        let power = exponents[column];
        if power == 0 {
            return None;
        }
        let powers = exponents
            .iter()
            .enumerate()
            .map(|(i, &e)| e - u32::from(i == column));
        let m = term(polynomial.variables().iter().zip(powers));
        Some(Expr::from(coefficient.clone() * BigInt::from(power)) * m)
    }));
    Ok(Polynomial::from_expr(&expression)?)
}

pub(super) fn validate_symbols(symbols: &[Symbol]) -> Result<()> {
    if symbols.iter().collect::<BTreeSet<_>>().len() != symbols.len() {
        return Err(AlgebraicStatisticsError::InvalidInput(
            "variable names must be distinct",
        ));
    }
    Ok(())
}

pub(super) fn check_limit(exceeded: bool, resource: &'static str, limit: usize) -> Result<()> {
    if exceeded {
        return Err(AlgebraicStatisticsError::ResourceLimit { resource, limit });
    }
    Ok(())
}

pub(super) fn bounded_product(
    left: &Polynomial,
    right: &Polynomial,
    limits: GroebnerLimits,
) -> Result<Polynomial> {
    check_limit(
        left.term_count()
            .checked_mul(right.term_count())
            .is_none_or(|pairs| pairs > limits.max_reduction_steps),
        "polynomial product term pairs",
        limits.max_reduction_steps,
    )?;
    let product = left.mul(right)?;
    check_limit(
        product.term_count() > limits.max_terms_per_polynomial,
        "polynomial product terms",
        limits.max_terms_per_polynomial,
    )?;
    Ok(product)
}

fn term(powers: impl IntoIterator<Item = (impl Into<Expr>, u32)>) -> Expr {
    Expr::mul(
        powers
            .into_iter()
            .filter(|(_, exponent)| *exponent != 0)
            .map(|(symbol, exponent)| {
                Expr::pow(symbol.into(), exponent).expect("nonnegative symbol power is defined")
            }),
    )
}
