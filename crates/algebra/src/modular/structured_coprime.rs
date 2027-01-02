//! Exact coprimality certificates for sparse polynomials in independent linear forms.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::Polynomial;
use crate::polynomial::Monomial;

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
    // Both forms have their first nonzero coefficient normalized to one.
    left_form != right_form
}

fn linear_power_form(polynomial: &Polynomial) -> Option<Vec<BigRational>> {
    // The lexicographically greatest term of a power is a pure power
    // of its first active variable. Recover the form from its neighbours.
    let (leading, scalar) = polynomial.terms.last_key_value()?;
    let pivot = leading.0.iter().position(|&e| e != 0)?;
    let degree = leading.0[pivot];
    let scale = scalar * BigInt::from(degree);
    let mut form = vec![BigRational::zero(); polynomial.variables().len()];
    form[pivot] = BigRational::one();
    let mut homogeneous_terms = 0;
    for (powers, coefficient) in polynomial.terms() {
        symrs_core::check_cancelled().ok()?;
        let total = powers.iter().try_fold(0u32, |sum, &e| sum.checked_add(e))?;
        if total == 0 {
            continue;
        }
        if total != degree {
            return None;
        }
        homogeneous_terms += 1;
        if powers[pivot] == degree - 1 {
            let axis = powers
                .iter()
                .enumerate()
                .find(|&(i, &e)| i != pivot && e == 1)?
                .0;
            form[axis] = coefficient / &scale;
        }
    }
    let active = form.iter().filter(|v| !v.is_zero()).count();
    if composition_count(active, degree)? != homogeneous_terms {
        return None;
    }

    // Moving one exponent to the pivot gives a strictly larger monomial.
    // The multinomial recurrence therefore checks every coefficient back
    // to the leading term; the support count above rules out missing terms.
    for (powers, coefficient) in polynomial.terms() {
        symrs_core::check_cancelled().ok()?;
        let Some(axis) = powers
            .iter()
            .enumerate()
            .position(|(i, &e)| i != pivot && e != 0)
        else {
            continue;
        };
        let mut neighbour = Monomial(powers.into());
        neighbour.0[axis] -= 1;
        neighbour.0[pivot] += 1;
        let previous = polynomial.terms.get(&neighbour)?;
        if coefficient * BigInt::from(powers[axis])
            != previous * &form[axis] * BigInt::from(neighbour.0[pivot])
        {
            return None;
        }
    }
    Some(form)
}

fn composition_count(variables: usize, degree: u32) -> Option<usize> {
    let n = (variables - 1).checked_add(degree as usize)?;
    let k = (variables - 1).min(degree as usize);
    let mut count = 1usize;
    for step in 1..=k {
        let next = count as u128 * (n - k + step) as u128 / step as u128;
        count = usize::try_from(next).ok()?;
    }
    Some(count)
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
    fn certifies_powers_without_materializing_the_degree_simplex() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let left = polynomial(Expr::pow(Expr::add([x.clone(), y.clone()]), 65).unwrap());
        let right = polynomial(Expr::pow(Expr::add([x, y * 2]), 65).unwrap());
        assert!(certifies_coprime_linear_powers(&left, &right));
        let mut altered = right.clone();
        *altered
            .terms
            .get_mut(&Monomial(Box::new([32, 33])))
            .unwrap() += BigRational::one();
        assert!(!certifies_coprime_linear_powers(&left, &altered));
        let symbols = (0..10)
            .map(|i| Expr::symbol(format!("x{i}")))
            .collect::<Vec<_>>();
        let left = polynomial(Expr::add(symbols.clone()));
        let right = polynomial(Expr::add([Expr::add(symbols), Expr::symbol("x1")]));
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
