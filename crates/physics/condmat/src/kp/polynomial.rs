//! Homogeneous monomial enumeration, exact substitution, and evaluation.

use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::{One, Zero};

pub(super) type Powers = Vec<usize>;
pub(super) type MomentumMap = Vec<Vec<(usize, BigRational)>>;

pub(super) fn monomials(dimension: usize, degree: usize) -> impl Iterator<Item = Powers> {
    let mut first = vec![0; dimension];
    if let Some(last) = first.last_mut() {
        *last = degree;
    }
    std::iter::successors(
        (dimension != 0 || degree == 0).then_some(first),
        move |powers| {
            let i = powers
                .iter()
                .enumerate()
                .skip(1)
                .rfind(|&(_, e)| *e != 0)?
                .0;
            let mut next = powers.clone();
            let remainder = next[i] - 1;
            next[i] = 0;
            next[i - 1] += 1;
            next[dimension - 1] = remainder;
            Some(next)
        },
    )
}

pub(super) fn substitute(
    powers: &[usize],
    momentum: &MomentumMap,
) -> BTreeMap<Powers, BigRational> {
    let mut shifted = vec![0; powers.len()];
    let mut coefficient = BigRational::one();
    for (&power, linear_form) in powers.iter().zip(momentum) {
        if power != 0
            && let [(variable, factor)] = linear_form.as_slice()
        {
            shifted[*variable] += power;
            coefficient *= exact_power(factor, power);
        }
    }
    let mut product = BTreeMap::from([(shifted, coefficient)]);
    for (&power, linear_form) in powers.iter().zip(momentum) {
        if linear_form.len() > 1 {
            for _ in 0..power {
                product = multiply_by_linear(product, linear_form);
            }
        }
    }
    product
}

pub(super) fn evaluate_monomial(powers: &[usize], point: &[BigRational]) -> BigRational {
    powers
        .iter()
        .zip(point)
        .filter(|(power, _)| **power != 0)
        .map(|(&power, value)| exact_power(value, power))
        .product()
}

fn multiply_by_linear(
    product: BTreeMap<Powers, BigRational>,
    linear_form: &[(usize, BigRational)],
) -> BTreeMap<Powers, BigRational> {
    let mut next = BTreeMap::<_, BigRational>::new();
    for (powers, coefficient) in product {
        for (variable, factor) in linear_form {
            let mut powers = powers.clone();
            powers[*variable] += 1;
            *next.entry(powers).or_default() += &coefficient * factor;
        }
    }
    next.retain(|_, coefficient| !coefficient.is_zero());
    next
}

fn exact_power(value: &BigRational, mut power: usize) -> BigRational {
    let mut base = value.clone();
    let mut result = BigRational::one();
    while power != 0 {
        if power & 1 != 0 {
            result *= &base;
        }
        power >>= 1;
        if power != 0 {
            base = &base * &base;
        }
    }
    result
}
