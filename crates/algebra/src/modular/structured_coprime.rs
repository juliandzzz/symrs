//! Exact coprimality certificates for sparse polynomials in independent linear forms.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::Polynomial;
use crate::polynomial::Monomial;

const MAX_VARIABLES: usize = 8;
const MAX_DEGREE: u32 = 64;
const MAX_TERMS: usize = 50_000;
const MAX_COEFFICIENT_BITS: u64 = 512;

/// Proves coprimality when each input is `c * L^d + k` and the linear forms differ.
///
/// The homogeneous component is checked coefficient-by-coefficient, not inferred
/// from sampled values. Independent rational linear forms are algebraically
/// independent, so nonzero univariate polynomials in them have no common factor.
pub(crate) fn certifies_coprime_linear_powers(left: &Polynomial, right: &Polynomial) -> bool {
    if left.variables() != right.variables() || left.variables().len() < 2 {
        return false;
    }
    let Some(left_form) = linear_power_form(left) else {
        return false;
    };
    let Some(right_form) = linear_power_form(right) else {
        return false;
    };
    linearly_independent(&left_form, &right_form)
}

fn linear_power_form(polynomial: &Polynomial) -> Option<Vec<BigRational>> {
    let variable_count = polynomial.variables().len();
    if !(2..=MAX_VARIABLES).contains(&variable_count) || polynomial.term_count() > MAX_TERMS {
        return None;
    }
    if polynomial.terms().any(|(_, coefficient)| {
        coefficient.numer().bits() > MAX_COEFFICIENT_BITS
            || coefficient.denom().bits() > MAX_COEFFICIENT_BITS
    }) {
        return None;
    }

    let mut degree = None;
    for (exponents, _) in polynomial.terms() {
        let total_degree = exponents
            .iter()
            .try_fold(0u32, |sum, exponent| sum.checked_add(*exponent))?;
        if total_degree == 0 {
            continue;
        }
        if degree.is_some_and(|known| known != total_degree) {
            return None;
        }
        degree = Some(total_degree);
    }
    let degree = degree?;
    if degree > MAX_DEGREE || bounded_composition_count(variable_count, degree)? > MAX_TERMS {
        return None;
    }

    let mut pivot = None;
    let mut scalar = None;
    for index in 0..variable_count {
        let mut exponents = vec![0; variable_count];
        exponents[index] = degree;
        if let Some(coefficient) = polynomial
            .terms
            .get(&Monomial(exponents.into_boxed_slice()))
            && !coefficient.is_zero()
        {
            pivot = Some(index);
            scalar = Some(coefficient.clone());
            break;
        }
    }
    let pivot = pivot?;
    let scalar = scalar?;
    let scale = &scalar * BigRational::from_integer(BigInt::from(degree));
    let mut form = vec![BigRational::zero(); variable_count];
    form[pivot] = BigRational::one();
    for index in 0..variable_count {
        if index == pivot {
            continue;
        }
        let mut exponents = vec![0; variable_count];
        exponents[pivot] = degree - 1;
        exponents[index] = 1;
        let coefficient = polynomial
            .terms
            .get(&Monomial(exponents.into_boxed_slice()))
            .cloned()
            .unwrap_or_else(BigRational::zero);
        form[index] = coefficient / &scale;
    }

    let mut factorials = Vec::with_capacity(degree as usize + 1);
    factorials.push(BigInt::one());
    for value in 1..=degree {
        factorials.push(factorials.last()? * BigInt::from(value));
    }
    let mut powers = vec![vec![BigRational::one()]; variable_count];
    for (index, value) in form.iter().enumerate() {
        for _ in 0..degree {
            let next = powers[index].last()? * value;
            powers[index].push(next);
        }
    }

    let mut expected = BTreeMap::new();
    let mut exponents = vec![0u32; variable_count];
    generate_power_terms(
        0,
        degree,
        degree,
        &mut exponents,
        &powers,
        &scalar,
        &factorials,
        &mut expected,
    );
    let actual = polynomial
        .terms
        .iter()
        .filter(|(monomial, _)| monomial.0.iter().copied().sum::<u32>() == degree)
        .map(|(monomial, coefficient)| (monomial.clone(), coefficient.clone()))
        .collect::<BTreeMap<_, _>>();
    (expected == actual).then_some(form)
}

#[allow(clippy::too_many_arguments)]
fn generate_power_terms(
    index: usize,
    remaining: u32,
    degree: u32,
    exponents: &mut [u32],
    powers: &[Vec<BigRational>],
    scalar: &BigRational,
    factorials: &[BigInt],
    terms: &mut BTreeMap<Monomial, BigRational>,
) {
    if index + 1 == exponents.len() {
        exponents[index] = remaining;
        let mut denominator = BigInt::one();
        for exponent in exponents.iter() {
            denominator *= &factorials[*exponent as usize];
        }
        let multinomial = &factorials[degree as usize] / denominator;
        let mut coefficient = scalar * BigRational::from_integer(multinomial);
        for (variable, exponent) in powers.iter().zip(exponents.iter()) {
            coefficient *= &variable[*exponent as usize];
        }
        if !coefficient.is_zero() {
            terms.insert(Monomial(exponents.to_vec().into_boxed_slice()), coefficient);
        }
        return;
    }
    for exponent in 0..=remaining {
        exponents[index] = exponent;
        generate_power_terms(
            index + 1,
            remaining - exponent,
            degree,
            exponents,
            powers,
            scalar,
            factorials,
            terms,
        );
    }
}

fn bounded_composition_count(variables: usize, degree: u32) -> Option<usize> {
    let n = variables.checked_add(degree as usize)?.checked_sub(1)?;
    let k = (variables - 1).min(degree as usize);
    let k = k.min(n - k);
    let mut result = 1u128;
    for step in 1..=k {
        result = result.checked_mul((n - k + step) as u128)? / step as u128;
        if result > MAX_TERMS as u128 {
            return None;
        }
    }
    usize::try_from(result).ok()
}

fn linearly_independent(left: &[BigRational], right: &[BigRational]) -> bool {
    for first in 0..left.len() {
        for second in first + 1..left.len() {
            if &left[first] * &right[second] != &left[second] * &right[first] {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Expr;

    fn polynomial(expression: Expr) -> Polynomial {
        Polynomial::from_expr(&expression).expect("test polynomial")
    }

    #[test]
    fn certifies_distinct_high_degree_linear_power_polynomials() {
        let variables = ["a", "b", "c", "d", "f", "g"].map(Expr::symbol);
        let left_form = Expr::add(variables.clone());
        let mut right_terms = variables;
        right_terms[0] *= 2;
        let right_form = Expr::add(right_terms);
        let left = polynomial(Expr::add([
            Expr::pow(left_form, 14).expect("power"),
            Expr::integer(3),
        ]));
        let right = polynomial(Expr::add([
            Expr::pow(right_form, 14).expect("power"),
            Expr::integer(4),
        ]));
        assert!(certifies_coprime_linear_powers(&left, &right));
    }

    #[test]
    fn refuses_proportional_forms_and_non_power_inputs() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let first = polynomial(Expr::add([
            Expr::pow(Expr::add([x.clone(), y.clone()]), 4).expect("power"),
            Expr::integer(3),
        ]));
        let proportional = polynomial(Expr::add([
            Expr::pow(
                Expr::add([
                    Expr::mul([Expr::integer(2), x.clone()]),
                    Expr::mul([Expr::integer(2), y.clone()]),
                ]),
                3,
            )
            .expect("power"),
            Expr::integer(5),
        ]));
        assert!(!certifies_coprime_linear_powers(&first, &proportional));
        let not_power = polynomial(Expr::add([
            Expr::pow(x, 4).expect("power"),
            y,
            Expr::integer(1),
        ]));
        assert!(!certifies_coprime_linear_powers(&first, &not_power));
    }
}
