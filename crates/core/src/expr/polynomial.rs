//! Direct canonical construction from polynomial support in any term order.

use std::collections::HashMap;

use num_rational::BigRational;
use num_traits::{One, Zero};
use rayon::prelude::*;

use super::{Expr, Inline, PARALLEL_TERM_THRESHOLD, Symbol};

// Larger exponents use a sparse cache: one high power must not allocate
// a vector indexed by its exponent. Both paths accept the full u32 range.
const DENSE_POWER_CACHE_THRESHOLD: u32 = 64;

/// An exact coefficient borrowed from a polynomial or stored as a machine integer.
#[derive(Clone, Copy, Debug)]
pub enum PolyTermCoeff<'a> {
    /// A signed integer, without a temporary rational allocation.
    Int(i64),
    /// A reduced rational with a positive denominator.
    Rational(&'a BigRational),
}

impl PolyTermCoeff<'_> {
    fn is_zero(self) -> bool {
        match self {
            Self::Int(n) => n == 0,
            Self::Rational(r) => r.is_zero(),
        }
    }

    fn is_one(self) -> bool {
        match self {
            Self::Int(n) => n == 1,
            Self::Rational(r) => r.is_one(),
        }
    }
}

impl From<PolyTermCoeff<'_>> for Expr {
    fn from(coeff: PolyTermCoeff<'_>) -> Self {
        match coeff {
            PolyTermCoeff::Int(n) => Self::from_i64(n),
            PolyTermCoeff::Rational(r) => Self::from_normalized_rational(r.clone()),
        }
    }
}

impl Expr {
    /// Constructs a canonical polynomial sum from `(exponents, coefficient)` terms.
    pub fn from_polynomial_terms<'a>(
        variables: &[Symbol],
        terms: impl IntoIterator<Item = (&'a [u32], &'a BigRational)>,
    ) -> Expr {
        Self::from_polynomial_coeff_terms(
            variables,
            terms
                .into_iter()
                .map(|(exp, coeff)| (exp, PolyTermCoeff::Rational(coeff))),
        )
    }

    /// Reuses symbols and powers across terms in any order. Duplicate support
    /// is combined by the ordinary sum constructor.
    pub fn from_polynomial_coeff_terms<'a>(
        variables: &[Symbol],
        terms: impl IntoIterator<Item = (&'a [u32], PolyTermCoeff<'a>)>,
    ) -> Expr {
        let mut raw: Vec<_> = terms.into_iter().filter(|(_, c)| !c.is_zero()).collect();
        if raw.is_empty() {
            return Self::from_i64(0);
        }
        let mut order: Vec<_> = (0..variables.len()).collect();
        order.sort_unstable_by_key(|&index| &variables[index]);
        let distinct = order.windows(2).all(|w| variables[w[0]] != variables[w[1]]);
        let matching = raw.iter().all(|(exp, _)| exp.len() == variables.len());
        if !distinct || !matching {
            let symbols: Vec<_> = variables.iter().map(Expr::symbol).collect();
            return Expr::add(raw.into_iter().map(|(exps, coeff)| {
                let powers = symbols
                    .iter()
                    .zip(exps)
                    .filter(|&(_, &e)| e != 0)
                    .map(|(sym, &e)| {
                        if e == 1 {
                            sym.clone()
                        } else {
                            Self::power_node(sym.clone(), e.into())
                        }
                    });
                Expr::mul(std::iter::once(Expr::from(coeff)).chain(powers))
            }));
        }

        let monotone =
            raw.windows(2).all(|w| w[0].0 < w[1].0) || raw.windows(2).all(|w| w[0].0 > w[1].0);
        if !monotone {
            raw.sort_unstable_by_key(|&(exp, _)| exp);
        }
        let duplicates = !monotone && raw.windows(2).any(|w| w[0].0 == w[1].0);

        let build = |chunk: &[(&[u32], PolyTermCoeff<'_>)]| {
            let symbols: Vec<_> = variables.iter().map(Expr::symbol).collect();
            let mut dense = vec![Vec::new(); symbols.len()];
            let mut sparse = HashMap::new();
            let mut power = |index: usize, exponent: u32| {
                let symbol = &symbols[index];
                if exponent == 1 {
                    return symbol.clone();
                }
                let make = || Self::power_node(symbol.clone(), exponent.into());
                if exponent > DENSE_POWER_CACHE_THRESHOLD {
                    return sparse.entry((index, exponent)).or_insert_with(make).clone();
                }
                let cache = &mut dense[index];
                let slot = (exponent - 2) as usize;
                if slot >= cache.len() {
                    cache.resize_with(slot + 1, || None);
                }
                cache[slot].get_or_insert_with(make).clone()
            };
            chunk
                .iter()
                .map(|&(exp, coeff)| Self::polynomial_term(exp, coeff, &order, &mut power))
                .collect::<Vec<_>>()
        };
        let terms = if raw.len() >= PARALLEL_TERM_THRESHOLD {
            // Within a chunk, every non-immortal symbol and power has a single
            // worker writing its refcount, including when its cache is dropped.
            raw.par_chunks(2048).flat_map_iter(build).collect()
        } else {
            build(&raw)
        };
        if duplicates {
            Self::add(terms)
        } else {
            Self::finish_commutative(terms, Vec::new(), 0, Inline::Add)
        }
    }

    fn polynomial_term(
        exps: &[u32],
        coeff: PolyTermCoeff<'_>,
        order: &[usize],
        power: &mut impl FnMut(usize, u32) -> Expr,
    ) -> Expr {
        let mut nonzero = exps.iter().enumerate().filter(|&(_, &e)| e > 0);
        let Some((index, &exp)) = nonzero.next() else {
            return Expr::from(coeff);
        };
        let len = 1 + nonzero.count() + usize::from(!coeff.is_one());
        if len == 1 {
            return power(index, exp);
        }

        // Canonical order: optional coefficient, symbols by name, then powers by base.
        let coefficient = (!coeff.is_one()).then(|| Expr::from(coeff));
        let symbols = order.iter().copied().filter(|&i| exps[i] == 1);
        let higher = order.iter().copied().filter(|&i| exps[i] > 1);
        let factors = symbols.chain(higher).map(|i| power(i, exps[i]));
        Expr::inline_node(Inline::Mul, len, coefficient.into_iter().chain(factors))
    }
}
