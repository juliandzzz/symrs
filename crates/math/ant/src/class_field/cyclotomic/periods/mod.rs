use std::collections::BTreeSet;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::UniPolynomial;

use super::{CyclotomicLimits, multiply_residues};
use crate::{AntError, Result};
use symrs_algebra::factorization::cyclotomic_polynomial;

pub(super) fn defining_period(
    modulus: u64,
    kernel: &BTreeSet<u64>,
    representatives: &[u64],
    limits: CyclotomicLimits,
) -> Result<(UniPolynomial, UniPolynomial)> {
    if representatives.len() == 1 {
        let polynomial = UniPolynomial::monomial(1, BigRational::one());
        check_bits(&polynomial, limits)?;
        return Ok((UniPolynomial::zero(), polynomial));
    }
    let phi = cyclotomic_polynomial(modulus as usize)?;
    if kernel.len() == 1 {
        check_bits(&phi, limits)?;
        return Ok((UniPolynomial::monomial(1, BigRational::one()), phi));
    }
    let conjugates = primitive_conjugates(modulus, kernel, representatives, &phi, limits)?;
    let polynomial = orbit_polynomial(&conjugates, &phi, limits)?;
    Ok((
        conjugates.into_iter().next().expect("identity coset"),
        polynomial,
    ))
}

fn primitive_conjugates(
    modulus: u64,
    kernel: &BTreeSet<u64>,
    representatives: &[u64],
    phi: &UniPolynomial,
    limits: CyclotomicLimits,
) -> Result<Vec<UniPolynomial>> {
    let mut conjugates = vec![UniPolynomial::zero(); representatives.len()];
    // The first |H| power sums determine each coset’s monic orbit polynomial
    // via Newton identities. The orbit polynomials have disjoint roots.
    for power in 1..=kernel.len() as u64 {
        let periods: Vec<_> = representatives
            .iter()
            .map(|&unit| {
                let exponent = multiply_residues(unit, power, modulus);
                power_sum(modulus, kernel, exponent, phi)
            })
            .collect();
        if periods.iter().skip(1).all(|period| period != &periods[0]) {
            for period in &periods {
                check_bits(period, limits)?;
            }
            return Ok(periods);
        }
        let refines_stabilizer = periods
            .iter()
            .zip(&conjugates)
            .skip(1)
            .any(|(period, conjugate)| period != &periods[0] && conjugate == &conjugates[0]);
        if !refines_stabilizer {
            continue;
        }

        // In the integral power basis, this radix exceeds every existing
        // coordinate difference, so a new distinction cannot cancel an old one.
        let bits = conjugates
            .iter()
            .map(UniPolynomial::coefficient_bits)
            .max()
            .unwrap_or(0);
        let radix = BigRational::from_integer(BigInt::one() << (bits + 1));
        for (conjugate, period) in conjugates.iter_mut().zip(periods) {
            *conjugate += period.scale(&radix);
            check_bits(conjugate, limits)?;
        }
        if conjugates
            .iter()
            .skip(1)
            .all(|conjugate| conjugate != &conjugates[0])
        {
            return Ok(conjugates);
        }
    }
    Err(AntError::Arithmetic(
        "cyclotomic periods did not separate the cosets",
    ))
}

fn power_sum(
    modulus: u64,
    kernel: &BTreeSet<u64>,
    exponent: u64,
    phi: &UniPolynomial,
) -> UniPolynomial {
    let mut coefficients = vec![BigRational::zero(); modulus as usize];
    for &member in kernel {
        coefficients[multiply_residues(exponent, member, modulus) as usize] += BigRational::one();
    }
    reduce(UniPolynomial::from_coefficients(coefficients), phi)
}

fn orbit_polynomial(
    conjugates: &[UniPolynomial],
    phi: &UniPolynomial,
    limits: CyclotomicLimits,
) -> Result<UniPolynomial> {
    let mut coefficients = vec![UniPolynomial::one()];
    for conjugate in conjugates {
        let old_len = coefficients.len();
        coefficients.push(UniPolynomial::one());
        for i in (0..old_len).rev() {
            let constant_term = reduce(&coefficients[i] * conjugate, phi);
            coefficients[i] = if i == 0 {
                -constant_term
            } else {
                &coefficients[i - 1] - constant_term
            };
            check_bits(&coefficients[i], limits)?;
        }
    }
    let rational_coefficients = coefficients
        .into_iter()
        .map(|coefficient| {
            let value = coefficient.coefficient(0);
            if coefficient.coefficients().len() > 1 || !value.is_integer() {
                return Err(AntError::Arithmetic(
                    "cyclotomic orbit polynomial is not integral",
                ));
            }
            Ok(value)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(UniPolynomial::from_coefficients(rational_coefficients))
}

fn check_bits(polynomial: &UniPolynomial, limits: CyclotomicLimits) -> Result<()> {
    if polynomial.coefficient_bits() > limits.max_coefficient_bits {
        return Err(AntError::ResourceLimit("cyclotomic coefficient bits"));
    }
    Ok(())
}

fn reduce(polynomial: UniPolynomial, phi: &UniPolynomial) -> UniPolynomial {
    polynomial
        .div_rem(phi)
        .expect("cyclotomic polynomial is nonzero")
        .1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn higher_power_sum_separates_colliding_cosets() {
        let kernel = BTreeSet::from([1, 5]);
        let phi = cyclotomic_polynomial(8).unwrap();
        assert!(power_sum(8, &kernel, 1, &phi).is_zero());
        assert!(power_sum(8, &kernel, 3, &phi).is_zero());
        let (generator, defining) =
            defining_period(8, &kernel, &[1, 3], CyclotomicLimits::default()).unwrap();
        assert_eq!(
            generator,
            UniPolynomial::monomial(2, BigRational::from_integer(2.into()))
        );
        assert_eq!(
            defining,
            UniPolynomial::from_coefficients(
                [4, 0, 1].map(|c| BigRational::from_integer(c.into()))
            )
        );
    }
}
