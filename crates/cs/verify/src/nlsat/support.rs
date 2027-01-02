//! Sparse polynomial support shared by specialization and projection.

use std::collections::BTreeMap;

use num_traits::{One, Signed};
use symrs::Polynomial;
use symrs_algebra::{CompactPoly, Monomial};

use super::NlsatLimits;

pub(super) type Coefficients = BTreeMap<u32, Polynomial>;

/// Only for conflict support, never for a signed atom. Scaling cannot change
/// root order. A monomial has the same zero locus as its square-free part.
pub(super) fn primitive(mut polynomial: Polynomial, limits: NlsatLimits) -> Polynomial {
    let Some((_, leading)) = polynomial.terms.last_key_value() else {
        return polynomial;
    };
    let bound = limits.algebraic.max_coefficient_bits;
    let mut bits = 0_u64;
    let mut denominators = 0_u64;
    for (powers, value) in polynomial.terms() {
        if powers
            .iter()
            .any(|&p| p as usize > limits.algebraic.max_degree)
        {
            return polynomial;
        }
        bits = bits.max(value.numer().bits());
        if !value.denom().is_one() {
            denominators = denominators.saturating_add(value.denom().bits());
        }
    }
    // Do not materialize an LCM whose numerator growth could exceed the limit.
    if bits.saturating_add(denominators) > bound {
        return polynomial;
    }
    if polynomial.term_count() == 1 {
        let (mut monomial, _) = polynomial.terms.pop_first().expect("one term");
        for power in &mut monomial.0 {
            *power = (*power).min(1);
        }
        polynomial
            .terms
            .insert(monomial, num_rational::BigRational::one());
        return polynomial;
    }
    if denominators == 0 && leading.is_one() {
        return polynomial;
    }
    let integral = CompactPoly::from_polynomial(&polynomial).0.primitive_part();
    if leading.is_negative() {
        integral.neg().to_polynomial()
    } else {
        integral.to_polynomial()
    }
}

pub(super) fn compact_support(polynomial: Polynomial) -> Polynomial {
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

    #[test]
    fn support_ignores_content_sign_and_monomial_multiplicity() {
        let limits = NlsatLimits::default();
        let x = v("x");
        let base = sub(pow(x.clone(), 2), v("y"));
        let scaled = p(Expr::mul([n(-6), base.clone()]));
        assert_eq!(primitive(scaled, limits), p(base));
        let repeated = p(Expr::mul([pow(x.clone(), 2), pow(v("y"), 4)]));
        assert_eq!(primitive(repeated, limits), p(Expr::mul([x, v("y")])));
    }
}
