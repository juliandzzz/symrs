use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::One;

use crate::{Expr, Symbol, UniPolynomial};

use super::root_sum;

pub(super) fn inverse_irreducible(
    base: &UniPolynomial,
    numerator: &UniPolynomial,
    multiplicity: usize,
    time: &Expr,
    dummy: &Symbol,
) -> Expr {
    // At a root r, write z = s - r and H(z) = Q(r + z) / z in Q[r]/(Q).
    // The residue is e^(rt) times [z^(m-1)] P(r + z) H(z)^(-m) e^(zt).
    let field = ResidueField(base);
    let numerator = field.taylor(numerator, multiplicity);
    let base_taylor = field.taylor(base, multiplicity + 1);
    let inverse = field.inverse_power(&base_taylor[1..], multiplicity);
    let mut factorial = BigInt::one();
    let coefficients: Vec<_> = (0..multiplicity)
        .map(|degree| {
            let order = multiplicity - 1 - degree;
            let value = (0..=order).fold(UniPolynomial::zero(), |sum, j| {
                sum.sub(&numerator[j].mul(&inverse[order - j]).neg())
            });
            let scale = BigRational::new(BigInt::one(), factorial.clone());
            factorial *= degree + 1;
            field
                .reduce(&value)
                .scale(&scale)
                .to_polynomial(dummy)
                .to_expr()
        })
        .collect();
    let weight = coefficients
        .into_iter()
        .rev()
        .reduce(|higher, lower| Expr::add([lower, Expr::mul([time.clone(), higher])]))
        .expect("a pole has positive multiplicity");
    let exponent = Expr::mul([Expr::symbol(dummy.name()), time.clone()]);
    root_sum(
        base,
        dummy,
        Expr::mul([weight, Expr::apply("exp", [exponent])]),
    )
}

pub(super) fn pole_numerator(
    numerator: &UniPolynomial,
    denominator: &UniPolynomial,
    base: &UniPolynomial,
    multiplicity: usize,
) -> UniPolynomial {
    let modulus = (0..multiplicity).fold(UniPolynomial::one(), |value, _| value.mul(base));
    let cofactor = denominator
        .exact_quotient(&modulus)
        .expect("exact pole factorization");
    // Modulo Q^m, only this pole contributes to N = Σ P_i (D/Q_i^m_i).
    let inverse = inverse_modulo(&cofactor, &modulus);
    polynomial_remainder(&numerator.mul(&inverse), &modulus)
}

struct ResidueField<'a>(&'a UniPolynomial);

impl ResidueField<'_> {
    fn reduce(&self, polynomial: &UniPolynomial) -> UniPolynomial {
        polynomial_remainder(polynomial, self.0)
    }

    fn taylor(&self, polynomial: &UniPolynomial, count: usize) -> Vec<UniPolynomial> {
        let mut derivative = polynomial.clone();
        let mut factorial = BigInt::one();
        (0..count)
            .map(|order| {
                let coefficient = self
                    .reduce(&derivative)
                    .scale(&BigRational::new(BigInt::one(), factorial.clone()));
                derivative = derivative.derivative();
                factorial *= order + 1;
                coefficient
            })
            .collect()
    }

    fn inverse_power(&self, series: &[UniPolynomial], power: usize) -> Vec<UniPolynomial> {
        let inverse = inverse_modulo(&series[0], self.0);
        let constant = (0..power).fold(UniPolynomial::one(), |value, _| {
            self.reduce(&value.mul(&inverse))
        });
        let mut coefficients = vec![constant];
        // B = H^(-m) satisfies H B' = -m H' B; compare terms of degree n - 1.
        for n in 1..series.len() {
            let negative_sum = (1..=n).fold(UniPolynomial::zero(), |sum, j| {
                let weight = BigRational::from_integer(BigInt::from(n - j + power * j));
                sum.sub(&series[j].mul(&coefficients[n - j]).scale(&weight))
            });
            let scale = BigRational::new(BigInt::one(), BigInt::from(n));
            coefficients.push(
                self.reduce(&self.reduce(&negative_sum).mul(&inverse))
                    .scale(&scale),
            );
        }
        coefficients
    }
}

fn inverse_modulo(value: &UniPolynomial, modulus: &UniPolynomial) -> UniPolynomial {
    let (mut previous, mut remainder) = (modulus.clone(), value.clone());
    let (mut left, mut right) = (UniPolynomial::zero(), UniPolynomial::one());
    while let Some((quotient, next)) = previous.div_rem(&remainder) {
        (previous, remainder) = (remainder, next);
        let next_coefficient = left.sub(&quotient.mul(&right));
        (left, right) = (right, next_coefficient);
    }
    assert_eq!(
        previous.degree(),
        Some(0),
        "a unit is coprime to its modulus"
    );
    left.scale(&previous.coefficient(0).recip())
}

fn polynomial_remainder(value: &UniPolynomial, modulus: &UniPolynomial) -> UniPolynomial {
    value
        .div_rem(modulus)
        .expect("nonzero polynomial modulus")
        .1
}
