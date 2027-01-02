//! Rational pullback and hyperexponential twist of scalar Weyl equations.

use std::collections::{BTreeMap, BTreeSet};

use super::coefficients::symbols;
use super::{
    Budget, Error, LeftGroebnerBasis, OreAction, OreAlgebra, OreLimits, OrePolynomial, Result,
    TermOrder,
};
use crate::math::DifferentialOreOperator;
use crate::{RationalFunction as Rat, Symbol};

impl LeftGroebnerBasis {
    /// Annihilating ideal of `g(x) f(u(x))` given an annihilator of `f`, a
    /// nonconstant rational argument `u`, and a closed rational one-form
    /// `d log(g)`. Give `(variable, 0)` for a trivial twist. The generator
    /// indices for [`super::Elimination`] follow this list; all other symbols
    /// in the coefficients are constant parameters.
    ///
    /// The calculation takes place over the rational function field; it does
    /// not assign branches or remove boundary terms for definite integration.
    pub fn differential_pullback(
        equation: &DifferentialOreOperator,
        argument: &Rat,
        log_gradient: &[(Symbol, Rat)],
        limits: OreLimits,
    ) -> Result<Self> {
        let mut budget = Budget::new(limits);
        let mut variables: BTreeSet<_> = log_gradient.iter().map(|(x, _)| x.clone()).collect();
        if variables.len() != log_gradient.len() {
            return Err(Error::InvalidRing);
        }
        variables.extend(symbols(argument).cloned());
        let mut gradient = Vec::with_capacity(log_gradient.len());
        let mut actions = Vec::with_capacity(log_gradient.len());
        for (i, (x, a)) in log_gradient.iter().enumerate() {
            budget.step()?;
            for (y, b) in &log_gradient[..i] {
                budget.step()?;
                if a.partial_derivative(y)? != b.partial_derivative(x)? {
                    return Err(Error::InvalidRing);
                }
            }
            variables.extend(symbols(a).cloned());
            gradient.push(argument.partial_derivative(x)?);
            actions.push(OreAction::Differential(x.clone()));
        }
        let pivot = gradient
            .iter()
            .position(|v| !v.is_zero())
            .ok_or(Error::InvalidRing)?;
        let eliminate = (0..actions.len()).filter(|&j| j != pivot).collect();
        let ring = OreAlgebra::new(
            variables.into_iter().collect(),
            actions,
            TermOrder::Elimination(eliminate),
        )?;
        let twisted = |i: usize| ring.generator(i)?.sub(&ring.scalar(&log_gradient[i].1)?);
        let du = twisted(pivot)?.scale(gradient[pivot].reciprocal()?)?;
        let mut relations = vec![substitute(&ring, equation, argument, &du, &mut budget)?];
        for (i, v) in gradient.into_iter().enumerate() {
            if i != pivot {
                relations.push(twisted(i)?.sub(&du.scale(v)?)?);
            }
        }
        Self::compute(&ring, &relations, limits)
    }
}

fn substitute(
    ring: &OreAlgebra,
    equation: &DifferentialOreOperator,
    argument: &Rat,
    du: &OrePolynomial,
    budget: &mut Budget,
) -> Result<OrePolynomial> {
    let mut coefficients = BTreeMap::new();
    for (i, k, c) in equation.terms() {
        budget.step()?;
        let exponent = u32::try_from(i).map_err(|_| Error::ExponentOverflow)?;
        let order = u32::try_from(k).map_err(|_| Error::ExponentOverflow)?;
        let term = argument
            .pow(exponent)?
            .mul(&Rat::from_rational(c.clone()))?;
        let coeff = coefficients.entry(order).or_insert_with(Rat::zero);
        *coeff = coeff.add(&term)?;
    }
    let Some((&order, _)) = coefficients.last_key_value().filter(|(k, _)| **k != 0) else {
        return Err(Error::InvalidRing);
    };
    // Build powers by left multiplication: each step differentiates only
    // once, including all chain-rule and gauge corrections.
    let mut power = ring.scalar(Rat::one())?;
    let mut result = OrePolynomial::default();
    for k in 0..=order {
        if k != 0 {
            power = ring.product(du, &power, budget)?;
        }
        if let Some(c) = coefficients.remove(&k) {
            result = result.add(&power.scale(c)?)?;
            budget.terms(result.terms().len())?;
        }
    }
    Ok(result)
}
