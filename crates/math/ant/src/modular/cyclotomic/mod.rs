use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;
use num_traits::{One, ToPrimitive};
use symrs_algebra::{UniPolynomial, ntheory::divisors};

use super::ModularLimits;
use crate::{AntError, Result};

/// An exact element of ℚ(ζₙ), with ζₙ = exp(2πi/n).
///
/// The polynomial representative is reduced modulo Φₙ. Representations in
/// different cyclotomic fields are not compared as abstract complex numbers.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CyclotomicValue {
    root_order: usize,
    polynomial: UniPolynomial,
}

impl CyclotomicValue {
    /// Returns the order n of the chosen root of unity.
    #[must_use]
    pub const fn root_order(&self) -> usize {
        self.root_order
    }

    /// Returns the reduced polynomial evaluated at ζₙ.
    #[must_use]
    pub const fn polynomial(&self) -> &UniPolynomial {
        &self.polynomial
    }

    /// Returns the rational value when the cyclotomic element lies in ℚ.
    #[must_use]
    pub fn as_rational(&self) -> Option<BigRational> {
        self.polynomial
            .degree()
            .is_none_or(|degree| degree == 0)
            .then(|| self.polynomial.coefficient(0))
    }

    pub(super) fn reduce(root_order: usize, coefficients: Vec<BigRational>) -> Self {
        let value = UniPolynomial::from_coefficients(coefficients);
        let modulus = cyclotomic_polynomial(root_order);
        let (_, polynomial) = value
            .div_rem(&modulus)
            .expect("cyclotomic polynomial is nonzero");
        Self {
            root_order,
            polynomial,
        }
    }
}

pub(super) fn check_root_order(order: BigInt, limits: ModularLimits) -> Result<usize> {
    order
        .to_usize()
        .filter(|&order| {
            order <= limits.max_cyclotomic_order
                && order
                    .checked_add(1)
                    .is_some_and(|size| std::alloc::Layout::array::<BigRational>(size).is_ok())
        })
        .ok_or(AntError::ResourceLimit("cyclotomic order"))
}

pub(crate) fn cyclotomic_polynomial(order: usize) -> UniPolynomial {
    let mut factors = Vec::<(usize, UniPolynomial)>::new();
    for divisor in divisors(&BigUint::from(order)) {
        let divisor = divisor.to_usize().expect("divisor fits its usize order");
        // xᵈ − 1 = ∏_(e | d) Φₑ(x), in increasing divisor order.
        let mut polynomial =
            UniPolynomial::monomial(divisor, BigRational::one()).sub(&UniPolynomial::one());
        for (index, factor) in &factors {
            if divisor.is_multiple_of(*index) {
                polynomial = polynomial
                    .div_rem(factor)
                    .expect("cyclotomic factor is nonzero")
                    .0;
            }
        }
        factors.push((divisor, polynomial));
    }
    factors.pop().expect("the cyclotomic order is positive").1
}
