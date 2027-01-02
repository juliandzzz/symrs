//! Coordinate changes and partial derivatives in explicitly ordered charts.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::Symbol;
use crate::polynomial::{Monomial, Polynomial};
use crate::rational::univariate::UniPolynomial;

use super::{CurveError, GenusLimits};

pub(super) type Terms<const N: usize> = BTreeMap<[u32; N], BigRational>;

pub(super) fn homogeneous(
    equation: &Polynomial,
    axes: [&Symbol; 3],
    limits: GenusLimits,
) -> Result<(Terms<3>, u32), CurveError> {
    let terms = in_coordinates(equation, axes, limits)?;
    let d = maximum_degree(&terms);
    if terms.keys().any(|e| degree(e) != u64::from(d)) {
        return Err(CurveError::InvalidInput(
            "a homogeneous plane equation is required",
        ));
    }
    Ok((terms, d))
}

pub(super) fn in_coordinates<const N: usize>(
    equation: &Polynomial,
    axes: [&Symbol; N],
    limits: GenusLimits,
) -> Result<Terms<N>, CurveError> {
    if axes.iter().enumerate().any(|(i, s)| axes[..i].contains(s)) {
        return Err(CurveError::InvalidInput(
            "curve coordinate symbols must be distinct",
        ));
    }
    let positions = equation
        .variables()
        .iter()
        .map(|symbol| {
            axes.iter()
                .position(|axis| *axis == symbol)
                .ok_or(CurveError::InvalidInput(
                    "curve equation uses an undeclared coordinate",
                ))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut terms = Terms::new();
    for (exponents, coefficient) in equation.terms().filter(|(_, c)| !c.is_zero()) {
        symrs_core::check_cancelled()?;
        if degree(exponents) > u64::from(limits.max_degree) {
            return Err(CurveError::LimitExceeded("curve degree"));
        }
        let mut powers = [0; N];
        for (&position, &exponent) in positions.iter().zip(exponents) {
            powers[position] = exponent;
        }
        terms.insert(powers, coefficient.clone());
    }
    if maximum_degree(&terms) == 0 {
        return Err(CurveError::InvalidInput(
            "a nonconstant plane equation is required",
        ));
    }
    Ok(terms)
}

pub(super) fn chart(terms: &Terms<3>, axes: [usize; 2]) -> Terms<2> {
    collect(
        terms
            .iter()
            .map(|(e, c)| ([e[axes[0]], e[axes[1]]], c.clone())),
    )
}

pub(super) fn shear(terms: &Terms<3>, d: u32, slope: &BigRational) -> Terms<3> {
    let linear: UniPolynomial = [slope.clone(), BigRational::one()].into_iter().collect();
    let powers: Vec<_> = (0..=d)
        .scan(UniPolynomial::one(), |p, _| {
            let power = p.clone();
            *p = p.mul(&linear);
            Some(power)
        })
        .collect();
    collect(terms.iter().flat_map(|(&[i, j, k], c)| {
        powers[i as usize]
            .coefficients()
            .iter()
            .enumerate()
            .map(move |(a, value)| {
                let a = a as u32;
                ([a, j + i - a, k], c * value)
            })
    }))
}

pub(super) fn partial(terms: &Terms<2>, axis: usize) -> Terms<2> {
    terms
        .iter()
        .filter(|(e, _)| e[axis] != 0)
        .map(|(&e, c)| {
            let mut powers = e;
            powers[axis] -= 1;
            (powers, c * BigInt::from(e[axis]))
        })
        .collect()
}

pub(super) fn to_polynomial<const N: usize>(terms: &Terms<N>, vars: &[Symbol; N]) -> Polynomial {
    let mut permutation: [usize; N] = std::array::from_fn(|i| i);
    permutation.sort_by_key(|&i| &vars[i]);
    Polynomial {
        variables: permutation.iter().map(|&i| vars[i].clone()).collect(),
        terms: terms
            .iter()
            .filter(|(_, c)| !c.is_zero())
            .map(|(e, c)| {
                (
                    Monomial(permutation.iter().map(|&i| e[i]).collect()),
                    c.clone(),
                )
            })
            .collect(),
    }
}

pub(super) fn variables() -> [Symbol; 2] {
    [Symbol::new("_curve_x"), Symbol::new("_curve_y")]
}

pub(super) fn maximum_degree<const N: usize>(terms: &Terms<N>) -> u32 {
    terms.keys().map(|e| degree(e) as u32).max().unwrap_or(0)
}

pub(super) fn degree(exponents: &[u32]) -> u64 {
    exponents.iter().map(|&e| u64::from(e)).sum()
}

fn collect<const N: usize>(terms: impl IntoIterator<Item = ([u32; N], BigRational)>) -> Terms<N> {
    let mut combined = Terms::new();
    for (exponents, coefficient) in terms {
        *combined.entry(exponents).or_default() += coefficient;
    }
    combined.retain(|_, c| !c.is_zero());
    combined
}
